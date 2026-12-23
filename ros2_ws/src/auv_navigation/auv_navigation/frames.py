"""
Rotations between the body frame and the world frame (numpy only, no ROS).

World: NED, x north, y east, z down.  Body: FRD, x forward, y right, z down.
Angles belong to the rotation R = Rz(yaw) * Ry(pitch) * Rx(roll), which turns body vectors into
world vectors.  Quaternions are stored as (x, y, z, w), the order of geometry_msgs/Quaternion;
q and -q are the same rotation.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def wrap_angle(angle: float) -> float:
    """Return the same direction as an angle in (-pi, pi] [rad]."""
    wrapped = math.remainder(angle, 2.0 * math.pi)
    return math.pi if wrapped <= -math.pi else wrapped


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Return the 3x3 matrix Rz(yaw) * Ry(pitch) * Rx(roll); angles in radians."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr]])


def rpy_to_quaternion(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Return the quaternion (x, y, z, w) of Rz(yaw) * Ry(pitch) * Rx(roll); angles in radians."""
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return np.array([
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy])


def quaternion_to_matrix(quaternion: Sequence[float]) -> np.ndarray:
    """Return the 3x3 rotation matrix of a unit quaternion (x, y, z, w)."""
    x, y, z, w = (float(value) for value in quaternion)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)]])


def quaternion_to_rpy(quaternion: Sequence[float]) -> np.ndarray:
    """
    Return roll, pitch and yaw [rad] of a unit quaternion (x, y, z, w).

    Roll and yaw are in (-pi, pi], pitch is in [-pi/2, pi/2].  Close to a pitch of +-90 deg roll
    and yaw are not unique.
    """
    x, y, z, w = (float(value) for value in quaternion)
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([roll, pitch, yaw])


def quaternion_multiply(first: Sequence[float], second: Sequence[float]) -> np.ndarray:
    """Return the product first * second: the rotation `second` followed by `first`."""
    ax, ay, az, aw = (float(value) for value in first)
    bx, by, bz, bw = (float(value) for value in second)
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz])


def quaternion_inverse(quaternion: Sequence[float]) -> np.ndarray:
    """Return the inverse rotation of a unit quaternion (x, y, z, w)."""
    x, y, z, w = (float(value) for value in quaternion)
    return np.array([-x, -y, -z, w])
