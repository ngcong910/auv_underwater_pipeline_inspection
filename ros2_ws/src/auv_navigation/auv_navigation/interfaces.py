"""
Data exchanged between the navigation modules and the node (numpy only, no ROS).

Units: m, s, rad.  World: NED (north, east, down; the origin lies on the water surface, so down is
the depth).  Body: FRD (forward, right, down), origin at the hull centre.  Quaternions are stored
as (x, y, z, w).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

import numpy as np

WORLD_FRAME = 'world_ned'
"""Name of the world frame, the same as in the messages of the simulator."""
BODY_FRAME = 'auv/base_link'
"""Name of the body frame."""


@dataclass(frozen=True, eq=False)
class StateEstimate:
    """
    Output of the state estimator, published as /auv/navigation/odometry.

    An estimate describes the origin of the body frame, not the place of a sensor.
    """

    stamp: float
    """ROS time for which the estimate is valid [s]."""
    position_ned: np.ndarray
    """Position of the body origin (north, east, down) [m], shape (3,)."""
    orientation: np.ndarray
    """Unit quaternion (x, y, z, w) that turns body vectors into world vectors, shape (4,)."""
    velocity_body: np.ndarray
    """Velocity over ground (surge, sway, heave) in the body frame [m/s], shape (3,)."""
    rates_body: np.ndarray
    """Angular rates (p, q, r) in the body frame [rad/s], shape (3,)."""
    pose_covariance: np.ndarray
    """Covariance of (x, y, z) [m^2] and (roll, pitch, yaw) [rad^2], shape (6, 6)."""
    twist_covariance: np.ndarray
    """Covariance of (u, v, w) [(m/s)^2] and (p, q, r) [(rad/s)^2], shape (6, 6)."""

    def check(self) -> None:
        """Raise a ValueError when a field has a wrong shape, NaN or no unit quaternion."""
        shapes = {'position_ned': (3,), 'orientation': (4,), 'velocity_body': (3,),
                  'rates_body': (3,), 'pose_covariance': (6, 6), 'twist_covariance': (6, 6)}
        if not (math.isfinite(self.stamp) and self.stamp >= 0.0):
            raise ValueError(f'StateEstimate.stamp = {self.stamp} is not a ROS time')
        for name, shape in shapes.items():
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != shape:
                raise ValueError(f'StateEstimate.{name} has shape {value.shape}, not {shape}')
            if not np.isfinite(value).all():
                raise ValueError(f'StateEstimate.{name} contains NaN or infinity')
        if abs(float(np.linalg.norm(self.orientation)) - 1.0) > 1e-3:
            raise ValueError('StateEstimate.orientation is not a unit quaternion')


@dataclass(frozen=True)
class GuidanceCommand:
    """Wanted motion of the vehicle, published as /auv/control/auto_command in the mode AUTO."""

    surge: float = 0.0
    """Forward velocity [m/s]."""
    sway: float = 0.0
    """Velocity to the right [m/s]."""
    heave: float = 0.0
    """Velocity along the body z axis, positive down [m/s]."""
    roll_rate: float = 0.0
    """Rate about the forward axis, positive right side down [rad/s]."""
    pitch_rate: float = 0.0
    """Rate about the right axis, positive nose up [rad/s]."""
    yaw_rate: float = 0.0
    """Rate about the down axis, positive turning right [rad/s]."""

    def as_tuple(self) -> tuple[float, float, float, float, float, float]:
        """Return (surge, sway, heave, roll_rate, pitch_rate, yaw_rate)."""
        return (self.surge, self.sway, self.heave,
                self.roll_rate, self.pitch_rate, self.yaw_rate)

    def check(self) -> None:
        """Raise a ValueError when a value is NaN or infinite."""
        if not all(math.isfinite(value) for value in self.as_tuple()):
            raise ValueError(f'GuidanceCommand contains NaN or infinity: {self.as_tuple()}')


class GuidanceStatus(Enum):
    """Progress of a guidance module, input of the mission logic."""

    RUNNING = 'running'
    SUCCEEDED = 'succeeded'
    FAILED = 'failed'


@dataclass(frozen=True)
class GuidanceResult:
    """Output of one step of a guidance module."""

    status: GuidanceStatus
    """Whether the task goes on, has been completed or cannot be completed."""
    command: GuidanceCommand | None = None
    """Wanted motion; None = nothing is published in this step."""
    detail: str = ''
    """Short text for the log and the status topic."""

    def check(self) -> None:
        """Raise an exception when a field has a wrong type or the command is not finite."""
        if not isinstance(self.status, GuidanceStatus):
            raise TypeError(f'GuidanceResult.status is {self.status!r}, not a GuidanceStatus')
        check_command(self.command, 'GuidanceResult.command')


def check_command(command: GuidanceCommand | None, name: str) -> None:
    """Raise an exception when this is neither None nor a GuidanceCommand with finite numbers."""
    if command is None:
        return
    if not isinstance(command, GuidanceCommand):
        raise TypeError(f'{name} is {command!r}, not a GuidanceCommand')
    command.check()


class GuidanceModule(Enum):
    """Guidance module that the mission logic wants to run; the value is its name in the log."""

    NONE = 'none'
    PIPELINE_SEARCH = 'pipeline_search'
    PIPELINE_FOLLOWING = 'pipeline_following'
    WAYPOINT_NAVIGATION = 'waypoint_navigation'
