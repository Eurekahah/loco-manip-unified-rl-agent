"""Offline checks for the IMU-only carry compensation."""
import math

import torch

from scripts.teleoperation.carry_attitude import CarryAttitude


def gravity(roll, pitch):
    return torch.tensor([[math.sin(pitch), -math.sin(roll) * math.cos(pitch),
                          -math.cos(roll) * math.cos(pitch)]])


def test_initial_pose_and_constant_slope_are_followed():
    carry = CarryAttitude()
    g = gravity(0.12, -0.18).repeat(2, 1)
    for _ in range(100):
        assert torch.linalg.vector_norm(carry.update(g, 0.02)) < 1e-6


def test_pitch_disturbance_is_attenuated():
    carry = CarryAttitude()
    dt = 0.02
    original, corrected = [], []
    for i in range(600):
        pitch = math.radians(5) * math.sin(2 * math.pi * 1.5 * i * dt)
        correction = carry.update(gravity(0, pitch), dt)
        if i > 100:
            original.append(pitch)
            corrected.append(pitch + float(correction[0, 1]))
    raw_rms = torch.tensor(original).square().mean().sqrt()
    corrected_rms = torch.tensor(corrected).square().mean().sqrt()
    assert corrected_rms < 0.4 * raw_rms


def test_angle_rate_limits_and_invalid_gravity():
    carry = CarryAttitude()
    dt = 0.02
    prior = carry.update(gravity(0, 0), dt)
    for _ in range(10):
        current = carry.update(gravity(0.4, 0.4), dt)
        assert float(current.norm()) <= math.radians(10) + 1e-6
        assert float((current - prior).norm()) <= 2.0 * dt + 1e-6
        prior = current
    for _ in range(10):
        current = carry.update(torch.tensor([[float("nan"), 0, -1.]]), dt)
        assert torch.isfinite(current).all()
    assert float(current.norm()) < 1e-6
    assert float(carry.update(gravity(0.4, 0.4), dt).norm()) < 1e-6


def test_subdegree_jitter_does_not_move_arm_target():
    carry = CarryAttitude()
    carry.update(gravity(0, 0), 0.02)
    for i in range(80):
        correction = carry.update(gravity(0, math.radians(0.3) * (-1)**i), 0.02)
        assert correction.abs().max() == 0
