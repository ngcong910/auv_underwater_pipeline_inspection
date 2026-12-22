"""Shared inertia-weighted 6-DOF thruster allocation matrix for MOLA AUV (NED / Stonefish ZYX).

Verified on Stonefish 1.6 via odometry step tests:
  - Surge (+X): forward (+0.400 m in 2 s)
  - Sway  (+Y): starboard right (+0.321 m in 2 s)
  - Heave (+Z): dive downward (+0.214 m in 2 s)
  - Yaw   (+):  turn right (+50.5 deg in 2 s)
"""

from __future__ import annotations

import numpy as np


THRUSTER_SPECS = [
    # (x, y, z, pitch_deg, yaw_deg) matching mola_auv_pipeline.scn / mola_auv_inspection.scn
    ( 0.3, -0.182, -0.105, -45.0, -135.0),  # T1 ThrusterLFU
    ( 0.3, -0.182,  0.105,  45.0, -135.0),  # T2 ThrusterLFD
    ( 0.3,  0.182, -0.105, -45.0,  135.0),  # T3 ThrusterRFU
    ( 0.3,  0.182,  0.105,  45.0,  135.0),  # T4 ThrusterRFD
    (-0.3, -0.182, -0.105,  45.0,  135.0),  # T5 ThrusterLBU
    (-0.3, -0.182,  0.105, -45.0,  135.0),  # T6 ThrusterLBD
    (-0.3,  0.182, -0.105,  45.0, -135.0),  # T7 ThrusterRBU
    (-0.3,  0.182,  0.105, -45.0, -135.0),  # T8 ThrusterRBD
]

MASS_KG = 29.637
IXX = 0.668
IYY = 2.359
IZZ = 2.478


def build_allocation_pinv() -> np.ndarray:
    """Return 8x6 inertia-weighted pseudo-inverse mapping [surge, sway, heave, roll, pitch, yaw] -> 8 setpoints."""
    b_mat = np.zeros((6, 8), dtype=np.float64)
    for idx, (x, y, z, pitch_deg, yaw_deg) in enumerate(THRUSTER_SPECS):
        p = np.radians(pitch_deg)
        w = np.radians(yaw_deg)
        # Stonefish BT_EULER_DEFAULT_ZYX: column 0 of Rz(w)*Ry(p) is (cos p cos w, cos p sin w, -sin p)
        fx = np.cos(p) * np.cos(w)
        fy = np.cos(p) * np.sin(w)
        fz = -np.sin(p)
        tx = y * fz - z * fy
        ty = z * fx - x * fz
        tz = x * fy - y * fx
        b_mat[:, idx] = [fx, fy, fz, tx, ty, tz]

    w_diag = np.diag([
        1.0 / np.sqrt(MASS_KG),
        1.0 / np.sqrt(MASS_KG),
        1.0 / np.sqrt(MASS_KG),
        1.0 / np.sqrt(IXX),
        1.0 / np.sqrt(IYY),
        1.0 / np.sqrt(IZZ),
    ])
    return np.linalg.pinv(w_diag @ b_mat)


# Thrust is quadratic in rotor speed and weaker forward than in reverse (thrust_coeff 0.08 / 0.11 in the .scn)
FORWARD_THRUST_RATIO = 0.08 / 0.11
LINEAR_BELOW_SETPOINT = 0.1  # avoids chatter around zero thrust


def force_to_setpoint(force: np.ndarray) -> np.ndarray:
    """Convert 8 allocated forces (1.0 = full reverse thrust) to rotor setpoints, preserving the wrench direction."""
    force = np.asarray(force, dtype=np.float64)
    limit = np.where(force > 0.0, FORWARD_THRUST_RATIO, 1.0)
    ratio = np.abs(force) / limit
    ratio = ratio / max(1.0, float(np.max(ratio)))
    mag = np.where(ratio < LINEAR_BELOW_SETPOINT ** 2, ratio / LINEAR_BELOW_SETPOINT, np.sqrt(ratio))
    return np.sign(force) * mag


class ThrusterAllocator:
    """Solve normalized [-1, 1] 8-thruster setpoints from 6-DOF body commands."""

    def __init__(self) -> None:
        self.pinv = build_allocation_pinv()

    def solve(self, cmd6: np.ndarray) -> np.ndarray:
        """Map 6-element body command [surge, sway, heave, roll, pitch, yaw] to 8 setpoints in [-1, 1]."""
        u = self.pinv @ np.asarray(cmd6, dtype=np.float64)
        mx = float(np.max(np.abs(u)))
        if mx > 1.0:
            u = u / mx
        return force_to_setpoint(u)
