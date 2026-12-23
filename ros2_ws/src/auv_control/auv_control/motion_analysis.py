"""
Judge the motion after a thruster or axis pulse (pure numpy, no ROS).

Used by thruster_test.py.  The motion comes from the ground truth of the simulator, so this is an
evaluation tool and must never be used inside a controller.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from auv_control.thruster_allocation import AXES
import numpy as np

WINDOW_ANGLE = math.radians(30.0)
"""A pulse is judged until the vehicle has turned by this angle; later the axes are mixed."""

UNITS = ('m/s', 'm/s', 'm/s', 'deg', 'deg', 'deg/s')
"""Units of Response.effect."""

SMALLEST = (0.003, 0.003, 0.003, 0.1, 0.1, 0.5)
"""Effect that counts as motion, in UNITS."""


@dataclass(frozen=True)
class Motion:
    """One sample of the true motion of the vehicle."""

    time: float
    """Time of reception [s]."""
    position: tuple[float, float, float]
    """Position of the hull centre in the world, NED [m]."""
    quaternion: tuple[float, float, float, float]
    """Attitude body -> world as x, y, z, w."""
    linear: tuple[float, float, float]
    """Velocity in the body frame [m/s]."""
    angular: tuple[float, float, float]
    """Rotation rate in the body frame [rad/s]."""


@dataclass(frozen=True)
class Response:
    """Reaction of the vehicle to one pulse, along the body axes at the start of the pulse."""

    effect: tuple[float, ...]
    """Change of the surge, sway and heave velocity [m/s], mean roll and pitch angle [deg], change
    of the yaw rate [deg/s]."""
    displacement: tuple[float, ...]
    """Distance moved [m]; the drift that was already there is subtracted."""
    window: float
    """Length of the part of the pulse that was judged [s]."""
    depth: float
    """Depth at the start [m]."""


def rotation_matrix(quaternion: Sequence[float]) -> np.ndarray:
    """Return the rotation matrix body -> world of a quaternion x, y, z, w."""
    x, y, z, w = np.asarray(quaternion, dtype=float) / np.linalg.norm(quaternion)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rotation_vector(matrix: np.ndarray) -> np.ndarray:
    """Return axis * angle [rad] of a rotation matrix (angles below 180 deg)."""
    axis = np.array([matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0],
                     matrix[1, 0] - matrix[0, 1]]) / 2.0
    sine = float(np.linalg.norm(axis))
    angle = math.atan2(sine, (float(np.trace(matrix)) - 1.0) / 2.0)
    return axis if sine < 1e-9 else axis / sine * angle


def analyse(samples: Sequence[Motion]) -> Response:
    """
    Describe what happened during one pulse.

    Translation and yaw are judged by the change of the velocity.  Roll and pitch are judged by the
    mean angle: the righting moment of the hull swings them back, so their rate changes its sign.

    :param samples: motion from the start to the end of the pulse, at least two samples.
    :return: response along the body axes.
    """
    if len(samples) < 2:
        raise ValueError('at least two motion samples are needed')
    first = samples[0]
    start = rotation_matrix(first.quaternion)
    angles = []
    last = first
    for sample in samples[1:]:
        angles.append(rotation_vector(start.T @ rotation_matrix(sample.quaternion)))
        last = sample
        if np.linalg.norm(angles[-1]) > WINDOW_ANGLE:
            break
    window = last.time - first.time
    roll, pitch, _ = np.degrees(np.mean(angles, axis=0)).tolist()
    yaw_rate = math.degrees(last.angular[2] - first.angular[2])
    moved = start.T @ (np.array(last.position) - np.array(first.position))
    drift = np.array(first.linear) * window
    change = np.array(last.linear) - np.array(first.linear)
    return Response(
        (*change.tolist(), roll, pitch, yaw_rate), tuple((moved - drift).tolist()), window,
        first.position[2])


def expected_axes(wrench: Sequence[float], share: float = 0.3) -> dict[int, float]:
    """
    Return the axes on which a wrench must be visible.

    :param wrench: [Fx, Fy, Fz, Mx, My, Mz] in N and N m.
    :param share: a force (moment) counts when it reaches this share of the largest one.
    :return: axis index -> sign, for forces and moments separately.
    """
    values = np.asarray(wrench, dtype=float)
    result = {}
    for part, floor in ((range(3), 0.02), (range(3, 6), 0.02)):
        largest = max(abs(values[axis]) for axis in part)
        for axis in part:
            if largest > floor and abs(values[axis]) >= share * largest:
                result[axis] = math.copysign(1.0, values[axis])
    return result


def wrong_axes(response: Response, expected: dict[int, float]) -> list[str]:
    """Return the names of the expected axes without motion or with motion to the wrong side."""
    return [AXES[axis] for axis, sign in expected.items()
            if response.effect[axis] * sign < SMALLEST[axis]]


def wrong_thrusters(thrust: Sequence[float], expected: Sequence[float]) -> list[int]:
    """
    Return the indices of the thrusters whose thrust does not fit the command.

    The tolerance is wide, because thrust drops when the thruster moves forwards through the water
    and rises when it moves backwards.

    :param thrust: thrust reported by the simulator [N].
    :param expected: static thrust for the command [N].
    """
    return [index for index, (seen, wanted) in enumerate(zip(thrust, expected))
            if abs(seen - wanted) > 0.35 * abs(wanted) + 0.3]


def describe(effect: Sequence[float], axes: Sequence[int]) -> str:
    """Write the effect on the given axes as text."""
    return ', '.join(f'{AXES[axis]} {effect[axis]:+.2f} {UNITS[axis]}' for axis in axes)


def table(rows: Sequence[Sequence[str]]) -> str:
    """Align the columns of a text table; the first row is the header."""
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    lines = ['  '.join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip()
             for row in rows]
    return '\n'.join([lines[0], '-' * (sum(widths) + 2 * (len(widths) - 1)), *lines[1:]])
