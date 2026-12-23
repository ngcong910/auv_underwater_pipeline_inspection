"""
Distribute a wanted force and moment over the eight thrusters (pure numpy, no ROS).

Conventions
-----------
- Wrench = [Fx, Fy, Fz, Mx, My, Mz] in N and N m, body frame FRD (x forward, y right, z down),
  moments about the centre of gravity.
- Forces are ordered T1..T8.  A positive force pushes the vehicle along the thruster's
  `direction` vector.  wrench = B @ forces, B is the 6x8 `allocation_matrix`.
- A setpoint u in [-1, 1] is the normalised rotor speed.  At zero speed through the water the
  propeller gives F = kT * rho * (u * n_max)^2 * D^4 * sign(u), with a smaller kT in reverse.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

AXES = ('surge', 'sway', 'heave', 'roll', 'pitch', 'yaw')


@dataclass(frozen=True)
class Thruster:
    """Description of one thruster in the body frame."""

    name: str
    position: tuple[float, float, float]
    """Propeller centre from the hull centre [m]."""
    direction: tuple[float, float, float]
    """Unit vector of the push on the vehicle for a positive command."""
    handedness: str
    """'right' or 'left' propeller."""
    max_force_forward: float
    """Force at u = +1 [N]."""
    max_force_reverse: float
    """Size of the force at u = -1 [N], a positive number."""


@dataclass(frozen=True)
class Allocation:
    """Result of one allocation."""

    forces: np.ndarray
    """Thruster forces T1..T8 after scaling [N]."""
    wrench: np.ndarray
    """Force and moment these forces produce [N, N m]."""
    saturation_ratio: float
    """Largest needed force divided by its limit, before scaling.  Above 1 the request was too
    large and all forces were reduced by this factor."""


def reaction_arm(kq: float, kt_forward: float, diameter: float) -> float:
    """Return the propeller torque per newton of forward thrust [m]."""
    return kq * diameter / kt_forward


def geometry_matrix(thrusters: Sequence[Thruster], center_of_gravity: Sequence[float],
                    torque_per_newton: float) -> np.ndarray:
    """
    Build the 6x8 matrix B from positions and directions.

    :param thrusters: thrusters in command order.
    :param center_of_gravity: reference point of the moments, from the hull centre [m].
    :param torque_per_newton: reaction torque of the propeller per newton of thrust [m].  It acts
        against the rotation: along -direction for a right-handed propeller, + for a left-handed.
    :return: matrix with one column per thruster.
    """
    columns = []
    for thruster in thrusters:
        direction = np.asarray(thruster.direction, dtype=float)
        arm = np.asarray(thruster.position, dtype=float) - np.asarray(center_of_gravity)
        sign = -1.0 if thruster.handedness == 'right' else 1.0
        moment = np.cross(arm, direction) + sign * torque_per_newton * direction
        columns.append(np.concatenate([direction, moment]))
    return np.array(columns).T


class ThrusterAllocation:
    """Minimum-norm allocation with a common scale factor when a thruster saturates."""

    def __init__(self, thrusters: Sequence[Thruster], matrix: np.ndarray) -> None:
        """
        Prepare the pseudo-inverse.

        :param thrusters: thrusters in command order (T1..T8).
        :param matrix: B, 6 x number of thrusters.
        """
        self.thrusters = tuple(thrusters)
        self.matrix = np.array(matrix, dtype=float)
        if self.matrix.shape != (6, len(self.thrusters)):
            raise ValueError(f'allocation matrix has shape {self.matrix.shape}, '
                             f'expected (6, {len(self.thrusters)})')
        if not np.all(np.isfinite(self.matrix)):
            raise ValueError('allocation matrix contains NaN or infinite numbers')
        if np.linalg.matrix_rank(self.matrix) < 6:
            raise ValueError('these thrusters cannot control all six axes (rank below 6)')
        self.force_forward = np.array([t.max_force_forward for t in self.thrusters], dtype=float)
        self.force_reverse = np.array([t.max_force_reverse for t in self.thrusters], dtype=float)
        if not (np.all(self.force_forward > 0.0) and np.all(self.force_reverse > 0.0)):
            raise ValueError('thruster force limits must be positive')
        self._inverse = np.linalg.pinv(self.matrix)

    @classmethod
    def from_file(cls, path: str | Path) -> ThrusterAllocation:
        """Load `config/thrusters.yaml` and check that its numbers agree with each other."""
        with open(path, encoding='utf-8') as stream:
            data = yaml.safe_load(stream)
        try:
            return cls.from_description(data)
        except (KeyError, TypeError) as error:
            raise ValueError(f'{path} is not a complete description of the thrusters '
                             f'({type(error).__name__}: {error})') from error

    @classmethod
    def from_description(cls, data: Mapping[str, Any]) -> ThrusterAllocation:
        """
        Build the allocation from the content of `config/thrusters.yaml`.

        The matrix in the file is compared with the thruster positions and directions, and the
        force limits with the thrust coefficients, so a file edited in one place only is refused.
        """
        model = data['thruster_model']
        diameter = float(model['propeller_diameter_m'])
        scale = (float(data['water_density_kg_m3']) * float(model['max_speed_rps']) ** 2
                 * diameter ** 4)
        forward = float(model['max_force_forward_n'])
        reverse = float(model['max_force_reverse_n'])
        for limit, name in ((forward, 'kt_forward'), (reverse, 'kt_reverse')):
            if abs(float(model[name]) * scale - limit) > 0.005 * limit:
                raise ValueError(f'force limit {limit} N does not match {name}: '
                                 'run generate_vehicle.py again')
        thrusters = [
            Thruster(
                name=str(entry['name']),
                position=_vector(entry['position_m']),
                direction=_vector(entry['direction']),
                handedness=str(entry['handedness']),
                max_force_forward=forward,
                max_force_reverse=reverse,
            )
            for entry in data['thrusters']
        ]
        matrix = np.array(data['allocation_matrix']['matrix'], dtype=float)
        arm = reaction_arm(float(model['kq']), float(model['kt_forward']), diameter)
        expected = geometry_matrix(thrusters, _vector(data['center_of_gravity_m']), arm)
        if matrix.shape != expected.shape or not np.allclose(matrix, expected, atol=1e-4):
            raise ValueError('allocation_matrix does not match the thruster positions: '
                             'run generate_vehicle.py again')
        return cls(thrusters, matrix)

    @property
    def names(self) -> tuple[str, ...]:
        """Return the thruster names in command order."""
        return tuple(thruster.name for thruster in self.thrusters)

    def solve(self, wrench: Sequence[float]) -> Allocation:
        """
        Find the thruster forces for a wanted wrench.

        The pseudo-inverse gives the solution with the smallest sum of squared forces.  When a
        thruster would exceed its limit, all forces are divided by the same factor: force and
        moment get smaller but keep their direction, so a saturated surge command does not turn
        into an unwanted yaw.

        :param wrench: [Fx, Fy, Fz, Mx, My, Mz] in N and N m, body FRD, about the CG.
        :return: forces, the wrench they really produce and the saturation ratio.
        """
        wanted = np.asarray(wrench, dtype=float)
        if wanted.shape != (6,) or not np.all(np.isfinite(wanted)):
            raise ValueError('a wrench needs six finite numbers')
        forces = self._inverse @ wanted
        ratio = float(np.max(self._load(forces)))
        if ratio > 1.0:
            forces = forces / ratio
        return Allocation(forces, self.matrix @ forces, ratio)

    def allocate(self, wrench: Sequence[float]) -> np.ndarray:
        """Return the thruster forces T1..T8 [N] for a wanted wrench, see `solve`."""
        return self.solve(wrench).forces

    def setpoints(self, wrench: Sequence[float]) -> np.ndarray:
        """Return the commands T1..T8 in [-1, 1] for a wanted wrench."""
        return self.force_to_setpoint(self.allocate(wrench))

    def wrench_from_forces(self, forces: Sequence[float]) -> np.ndarray:
        """Return the wrench [N, N m] produced by the forces T1..T8 [N]."""
        return self.matrix @ np.asarray(forces, dtype=float)

    def force_to_setpoint(self, forces: Sequence[float]) -> np.ndarray:
        """
        Convert forces [N] to commands in [-1, 1], the exact inverse of the thrust law.

        There is no dead zone and no linearised part around zero.  The slope is infinite at zero
        force, so a small force already needs a visible rotor speed: 1 % of the force is 10 % of
        the speed.  Forces beyond the limits give -1 or +1.
        """
        values = np.asarray(forces, dtype=float)
        return np.sign(values) * np.sqrt(np.minimum(self._load(values), 1.0))

    def setpoint_to_force(self, setpoints: Sequence[float]) -> np.ndarray:
        """Return the static thrust [N] for commands in [-1, 1] (vehicle at rest)."""
        values = np.clip(np.asarray(setpoints, dtype=float), -1.0, 1.0)
        limit = np.where(values >= 0.0, self.force_forward, self.force_reverse)
        return values * np.abs(values) * limit

    def max_wrench(self, axis: int, sign: float = 1.0) -> float:
        """
        Return the largest pure force [N] or moment [N m] along one axis.

        :param axis: index in AXES.
        :param sign: positive or negative direction of that axis.
        :return: size of the wrench at which the first thruster saturates, all other axes zero.
        """
        unit = np.zeros(6)
        unit[axis] = 1.0 if sign >= 0.0 else -1.0
        return 1.0 / float(np.max(self._load(self._inverse @ unit)))

    def _load(self, forces: np.ndarray) -> np.ndarray:
        """Return every force as a fraction of the limit in its own direction."""
        return np.where(forces >= 0.0, forces / self.force_forward, -forces / self.force_reverse)


def _vector(values: Sequence[float]) -> tuple[float, float, float]:
    """Convert three numbers from YAML to a tuple of floats."""
    x, y, z = (float(value) for value in values)
    return x, y, z
