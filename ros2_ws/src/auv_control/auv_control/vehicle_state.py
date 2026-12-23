"""
Command and feedback types given to the controllers (pure Python, no ROS).

Frames: world NED (depth positive down), body FRD (x forward, y right, z down).  Units: m, s, rad.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

from auv_control.safety import all_finite, FreshnessMonitor

SOURCE_SENSORS = 'sensors'
SOURCE_NAVIGATION = 'navigation'
SOURCES = (SOURCE_SENSORS, SOURCE_NAVIGATION)

IMU = 'imu'
PRESSURE = 'pressure'
DVL = 'dvl'
ALTITUDE = 'altitude'
NAVIGATION = 'navigation'

NAN = math.nan


@dataclass(frozen=True)
class MotionCommand:
    """Wanted body velocity, the content of the manual and automatic command topics."""

    u: float = 0.0
    """Surge [m/s], positive forward."""
    v: float = 0.0
    """Sway [m/s], positive to the right."""
    w: float = 0.0
    """Heave [m/s], positive down."""
    p: float = 0.0
    """Roll rate [rad/s], positive right side down."""
    q: float = 0.0
    """Pitch rate [rad/s], positive nose up."""
    r: float = 0.0
    """Yaw rate [rad/s], positive turning right."""

    def as_tuple(self) -> tuple[float, float, float, float, float, float]:
        """Return (u, v, w, p, q, r)."""
        return self.u, self.v, self.w, self.p, self.q, self.r


@dataclass(frozen=True)
class VehicleState:
    """
    Feedback for one control step.

    A quantity that is not available (sensor silent, DVL without bottom lock, ...) is NaN and its
    `*_valid` flag is False.  A controller that ignores the flag therefore returns NaN, and the
    control loop answers with zero thrust instead of acting on an old value.
    """

    roll: float = NAN
    """Roll angle [rad], rotation order Rz(yaw) * Ry(pitch) * Rx(roll)."""
    pitch: float = NAN
    """Pitch angle [rad], positive nose up."""
    yaw: float = NAN
    """Heading [rad] in (-pi, pi], 0 = north, positive to the east."""
    p: float = NAN
    """Roll rate, body frame [rad/s]."""
    q: float = NAN
    """Pitch rate, body frame [rad/s]."""
    r: float = NAN
    """Yaw rate, body frame [rad/s]."""
    depth: float = NAN
    """Depth below the surface [m], positive down."""
    altitude: float = NAN
    """Height above the bottom, measured by the altimeter [m], positive up."""
    u: float = NAN
    """Surge velocity over ground, body frame [m/s]."""
    v: float = NAN
    """Sway velocity over ground, body frame [m/s]."""
    w: float = NAN
    """Heave velocity over ground, body frame [m/s]."""
    attitude_valid: bool = False
    """True when roll, pitch, yaw, p, q, r are fresh."""
    depth_valid: bool = False
    """True when depth is fresh."""
    altitude_valid: bool = False
    """True when altitude is fresh and the altimeter sees the bottom."""
    velocity_valid: bool = False
    """True when u, v, w are fresh."""


def quaternion_to_euler(x: float, y: float, z: float, w: float) -> tuple[float, float, float]:
    """Convert a quaternion to (roll, pitch, yaw) [rad] for R = Rz(yaw) * Ry(pitch) * Rx(roll)."""
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not (math.isfinite(norm) and norm > 1e-6):
        return NAN, NAN, NAN
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


class StateTracker:
    """
    Keep the newest value of every sensor and build the feedback of one control step.

    With the source `sensors` the values are the raw measurements: attitude and rates from the
    IMU, depth of the pressure sensor (not of the hull centre), velocity of the DVL.  Nothing is
    filtered, fused or moved to another point.  With the source `navigation` these values come from
    the estimate of the navigation node.  The altitude always comes from the altimeter.
    """

    def __init__(self, source: str, timeouts: Mapping[str, float]) -> None:
        """
        Start without any value.

        :param source: one of SOURCES.
        :param timeouts: largest accepted age [s] of imu, pressure, dvl, altitude, navigation.
        """
        if source not in SOURCES:
            raise ValueError(f'feedback source "{source}" is not one of {SOURCES}')
        self.source = source
        self.freshness = FreshnessMonitor(timeouts)
        nothing = (NAN, NAN, NAN)
        self._attitude: dict[str, tuple[float, ...]] = {IMU: nothing * 2, NAVIGATION: nothing * 2}
        self._depth = {PRESSURE: NAN, NAVIGATION: NAN}
        self._velocity: dict[str, tuple[float, ...]] = {DVL: nothing, NAVIGATION: nothing}
        self._altitude = NAN

    @property
    def inputs(self) -> tuple[str, ...]:
        """Return the names of the inputs used by the selected source."""
        if self.source == SOURCE_NAVIGATION:
            return NAVIGATION, ALTITUDE
        return IMU, PRESSURE, DVL, ALTITUDE

    def set_imu(self, angles: Sequence[float], rates: Sequence[float], now: float) -> None:
        """Store roll, pitch, yaw [rad] and p, q, r [rad/s] of the IMU."""
        self._attitude[IMU] = (*angles, *rates)
        self.freshness.feed(IMU, now)

    def set_depth(self, depth: float, now: float) -> None:
        """Store the depth of the pressure sensor [m]."""
        self._depth[PRESSURE] = depth
        self.freshness.feed(PRESSURE, now)

    def set_dvl(self, velocity: Sequence[float], bottom_lock: bool, now: float) -> None:
        """Store the DVL velocity [m/s]; without bottom lock the numbers have no meaning."""
        self._velocity[DVL] = tuple(velocity) if bottom_lock else (NAN, NAN, NAN)
        self.freshness.feed(DVL, now)

    def set_altitude(self, altitude: float, now: float) -> None:
        """Store the height above the bottom [m]; a negative value means that it is not seen."""
        self._altitude = altitude if altitude >= 0.0 else NAN
        self.freshness.feed(ALTITUDE, now)

    def set_navigation(self, angles: Sequence[float], rates: Sequence[float], depth: float,
                       velocity: Sequence[float], now: float) -> None:
        """Store the estimate of the navigation node: angles, body rates, depth, body velocity."""
        self._attitude[NAVIGATION] = (*angles, *rates)
        self._depth[NAVIGATION] = depth
        self._velocity[NAVIGATION] = tuple(velocity)
        self.freshness.feed(NAVIGATION, now)

    def state(self, now: float) -> VehicleState:
        """Return the feedback at the time now; old or missing values are NaN."""
        if self.source == SOURCE_NAVIGATION:
            attitude_from = depth_from = velocity_from = NAVIGATION
        else:
            attitude_from, depth_from, velocity_from = IMU, PRESSURE, DVL
        attitude = self._attitude[attitude_from]
        depth = self._depth[depth_from]
        velocity = self._velocity[velocity_from]
        attitude_ok = self.freshness.is_fresh(attitude_from, now) and all_finite(attitude)
        depth_ok = self.freshness.is_fresh(depth_from, now) and math.isfinite(depth)
        velocity_ok = self.freshness.is_fresh(velocity_from, now) and all_finite(velocity)
        altitude_ok = self.freshness.is_fresh(ALTITUDE, now) and math.isfinite(self._altitude)
        return VehicleState(
            *(attitude if attitude_ok else (NAN,) * 6),
            depth if depth_ok else NAN,
            self._altitude if altitude_ok else NAN,
            *(velocity if velocity_ok else (NAN,) * 3),
            attitude_valid=attitude_ok, depth_valid=depth_ok, altitude_valid=altitude_ok,
            velocity_valid=velocity_ok)
