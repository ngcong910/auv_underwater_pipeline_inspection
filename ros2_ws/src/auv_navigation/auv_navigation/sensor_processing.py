"""
Conversion of incoming messages into checked samples in SI units (complete, no ROS import).

The parsers read the messages by attribute name, so every object with the same fields works:

- sensor_msgs/Imu: orientation of the sensor in the NED world, rates, specific force,
- sensor_msgs/FluidPressure: gauge pressure [Pa], 0 at the surface (no atmospheric pressure),
- stonefish_ros2/DVL: velocity over ground and altitude,
- sensor_msgs/Range: altitude,
- geometry_msgs/PoseWithCovarianceStamped and PolygonStamped: pipeline seen by auv_perception.

Rules used everywhere:

- A quantity that was not measured is NaN and `valid` is False.  Code that forgets to look at
  `valid` then produces NaN, which is noticed, instead of a wrong number that looks normal.
- An altitude below zero means "no bottom lock".  The simulator still sends a velocity of zero
  plus noise with an ordinary covariance in that case; it is not a measurement.
- Nothing is filtered, fused or moved to another point of the vehicle.  Depth is the depth of the
  pressure sensor and the velocity is the velocity of the DVL, both at their mounting points.
- `stamp` is the time in the message header.  The simulator writes the time of publishing there,
  which is up to one physics step later than the measurement.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

from auv_navigation import frames
from auv_navigation.node_support import Level, require, stamp_to_seconds, StatusEntry
import numpy as np

IMU = 'imu'
PRESSURE = 'pressure'
DVL = 'dvl'
ALTITUDE = 'altitude'
PIPELINE_POSE = 'pipeline_pose'
PIPELINE_CENTERLINE = 'pipeline_centerline'

VEHICLE_SENSORS = (IMU, PRESSURE, DVL, ALTITUDE)
"""Inputs that belong to the vehicle; the simulator always publishes them."""
PERCEPTION_INPUTS = (PIPELINE_POSE, PIPELINE_CENTERLINE)
"""Inputs from auv_perception; they are missing until the vision modules are written."""

QUATERNION_NORM_TOLERANCE = 0.05
"""Largest accepted difference between the length of a received quaternion and 1."""
CLOCK_RESTART = 1.0
"""A stamp that goes back by more than this [s] is a restarted clock, not a late message."""
LATENCY_WARNING = 0.5
"""Difference between the stamp and the time of reception that is reported [s]."""


@dataclass(frozen=True)
class SensorParameters:
    """Settings of the sensor input, ROS parameters `sensors.*`."""

    water_density: float = 1025.0
    """Water density [kg/m^3] (assumption, the same value as in the simulated water)."""
    gravity: float = 9.81
    """Gravity [m/s^2], the value used by the simulator."""
    pressure_max: float = 1.0e6
    """Upper limit of the pressure sensor, gauge [Pa] (assumption); a reading at the limit is
    clipped and therefore invalid."""
    imu_mount_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Rotation of the IMU axes in the body frame, roll pitch yaw [deg] (assumption)."""
    dvl_mount_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Rotation of the DVL axes in the body frame, roll pitch yaw [deg] (assumption)."""
    imu_timeout_s: float = 0.1
    """Largest accepted age of an IMU sample [s], nominal rate 100 Hz."""
    pressure_timeout_s: float = 0.3
    """Largest accepted age of a pressure sample [s], nominal rate 20 Hz."""
    dvl_timeout_s: float = 0.5
    """Largest accepted age of a DVL sample [s], nominal rate 10 Hz."""
    altitude_timeout_s: float = 0.5
    """Largest accepted age of an altitude sample [s], nominal rate 10 Hz."""
    pipeline_timeout_s: float = 0.5
    """Largest accepted age of the pipeline measurements of auv_perception [s], counted from
    the time of the camera image."""

    def __post_init__(self) -> None:
        """Refuse values that make no physical sense."""
        for name in ('water_density', 'gravity', 'pressure_max'):
            require(getattr(self, name) > 0.0, f'parameter sensors.{name} must be positive')
        for name, timeout in self.timeouts().items():
            require(timeout > 0.0, f'the timeout of the input {name} must be positive')

    def timeouts(self) -> dict[str, float]:
        """Return the largest accepted age of every input [s]."""
        return {
            IMU: self.imu_timeout_s,
            PRESSURE: self.pressure_timeout_s,
            DVL: self.dvl_timeout_s,
            ALTITUDE: self.altitude_timeout_s,
            PIPELINE_POSE: self.pipeline_timeout_s,
            PIPELINE_CENTERLINE: self.pipeline_timeout_s}


# --------------------------------------------------------------------------------------- samples
@dataclass(frozen=True, eq=False)
class ImuSample:
    """One IMU measurement, turned into the body frame."""

    stamp: float
    """Time in the message header [s]."""
    orientation: np.ndarray
    """Unit quaternion (x, y, z, w), body -> world NED, shape (4,)."""
    rpy: np.ndarray
    """Roll, pitch, yaw [rad] of the same orientation, shape (3,)."""
    angular_velocity: np.ndarray
    """Body rates p, q, r [rad/s], shape (3,)."""
    linear_acceleration: np.ndarray
    """Specific force [m/s^2], shape (3,): (0, 0, -9.81) when the vehicle is level and at rest."""
    orientation_covariance: np.ndarray
    """Covariance of roll, pitch, yaw [rad^2], shape (3, 3)."""
    angular_velocity_covariance: np.ndarray
    """Covariance of p, q, r [(rad/s)^2], shape (3, 3)."""
    linear_acceleration_covariance: np.ndarray
    """Covariance of the specific force [(m/s^2)^2], shape (3, 3)."""
    valid: bool
    """True when all three quantities were measured."""
    problem: str = ''
    """Reason why the sample is not valid."""


@dataclass(frozen=True)
class PressureSample:
    """One pressure measurement."""

    stamp: float
    """Time in the message header [s]."""
    pressure: float
    """Gauge pressure [Pa]."""
    depth: float
    """Depth of the pressure sensor below the surface [m], positive down: p / (rho g)."""
    depth_variance: float
    """Variance of the depth [m^2], 0 = not known."""
    valid: bool
    """True when depth is a measurement."""
    problem: str = ''
    """Reason why the sample is not valid."""


@dataclass(frozen=True, eq=False)
class DvlSample:
    """One DVL measurement, turned into the body axes."""

    stamp: float
    """Time in the message header [s]."""
    velocity: np.ndarray
    """Velocity of the DVL over the ground in body axes [m/s], shape (3,); NaN when not valid."""
    velocity_covariance: np.ndarray
    """Covariance of the velocity [(m/s)^2], shape (3, 3)."""
    altitude: float
    """Distance from the DVL to the bottom along the DVL axis [m], NaN without bottom lock."""
    bottom_lock: bool
    """True when the beams found the bottom; False when it is too far away or too close."""
    valid: bool
    """True when the velocity is a measurement."""
    problem: str = ''
    """Reason why the velocity is not valid."""


@dataclass(frozen=True)
class AltitudeSample:
    """One altitude measurement."""

    stamp: float
    """Time in the message header [s]."""
    altitude: float
    """Distance to the bottom along the sensor axis [m], NaN when not valid."""
    min_range: float
    """Smallest distance the sensor can measure [m]."""
    max_range: float
    """Largest distance the sensor can measure [m]."""
    valid: bool
    """True when altitude is a measurement."""
    problem: str = ''
    """Reason why the sample is not valid."""


@dataclass(frozen=True, eq=False)
class PipelinePoseSample:
    """
    Place and direction of the pipeline seen by the camera, in the body frame.

    The pipe frame has its x axis along the pipe in the direction of travel, y to the right and z
    away from the top of the pipe (T, N and -U of the pipe surface coordinates).
    """

    stamp: float
    """Time at which the camera image was taken [s]."""
    position: np.ndarray
    """Point of the pipe axis closest to the body origin (forward, right, down) [m]."""
    orientation: np.ndarray
    """Unit quaternion (x, y, z, w), pipe frame -> body frame."""
    covariance: np.ndarray
    """Covariance of x, y, z [m^2] and of the rotations about x, y, z [rad^2], shape (6, 6)."""
    valid: bool
    """True when position and orientation are usable numbers."""
    problem: str = ''
    """Reason why the sample is not valid."""


@dataclass(frozen=True, eq=False)
class PipelineCenterlineSample:
    """Centre line of the pipeline in the camera image."""

    stamp: float
    """Time at which the camera image was taken [s]."""
    points: np.ndarray
    """Points (x, y) in normalised image coordinates, shape (n, 2): (0, 0) = upper left corner,
    (1, 1) = lower right corner, ordered from the lower image border (near) to the upper one."""
    valid: bool
    """True when there are at least two usable points."""
    problem: str = ''
    """Reason why the sample is not valid."""


# --------------------------------------------------------------------------------------- parsers
def _vector(value: Any) -> np.ndarray:
    """Read a geometry_msgs/Vector3 or Point."""
    return np.array([value.x, value.y, value.z], dtype=float)


def _quaternion(value: Any) -> np.ndarray:
    """Read a geometry_msgs/Quaternion."""
    return np.array([value.x, value.y, value.z, value.w], dtype=float)


def _constant(array: np.ndarray) -> np.ndarray:
    """Make an array read-only: all modules share the same sample."""
    array.setflags(write=False)
    return array


def _mount_matrix(rpy_deg: tuple[float, float, float]) -> np.ndarray:
    """Return the rotation sensor -> body of a mounting angle in degrees."""
    return frames.rpy_to_matrix(*(math.radians(angle) for angle in rpy_deg))


def _is_unit(quaternion: np.ndarray) -> bool:
    """Return True for a finite quaternion of length 1 within the tolerance."""
    if not np.isfinite(quaternion).all():
        return False
    return abs(float(np.linalg.norm(quaternion)) - 1.0) <= QUATERNION_NORM_TOLERANCE


def parse_imu(message: Any, parameters: SensorParameters) -> ImuSample:
    """
    Convert a sensor_msgs/Imu.

    A covariance whose first element is -1 means "not measured" in ROS and is respected.

    :param message: IMU message; orientation, rates and specific force in the sensor frame.
    :param parameters: mounting angles.
    """
    nan3 = np.full(3, math.nan)
    rotation = _mount_matrix(parameters.imu_mount_rpy_deg)
    covariances = [np.asarray(values, dtype=float).reshape(3, 3) for values in (
        message.orientation_covariance, message.angular_velocity_covariance,
        message.linear_acceleration_covariance)]
    problems = []

    quaternion = _quaternion(message.orientation)
    if covariances[0][0, 0] < 0.0:
        problems.append('no orientation in the message')
    elif not _is_unit(quaternion):
        problems.append('orientation is not a unit quaternion')
    if problems:
        quaternion, rpy = np.full(4, math.nan), nan3.copy()
    else:
        quaternion = quaternion / np.linalg.norm(quaternion)
        mount = frames.rpy_to_quaternion(
            *(math.radians(angle) for angle in parameters.imu_mount_rpy_deg))
        quaternion = frames.quaternion_multiply(quaternion, frames.quaternion_inverse(mount))
        rpy = frames.quaternion_to_rpy(quaternion)

    vectors = []
    for name, value, covariance in (
            ('angular velocity', message.angular_velocity, covariances[1]),
            ('linear acceleration', message.linear_acceleration, covariances[2])):
        vector = _vector(value)
        if covariance[0, 0] < 0.0:
            problems.append(f'no {name} in the message')
            vector = nan3.copy()
        elif not np.isfinite(vector).all():
            problems.append(f'{name} is not finite')
            vector = nan3.copy()
        vectors.append(rotation @ vector)

    return ImuSample(
        stamp_to_seconds(message.header.stamp), _constant(quaternion), _constant(rpy),
        _constant(vectors[0]), _constant(vectors[1]),
        *(_constant(rotation @ covariance @ rotation.T) for covariance in covariances),
        valid=not problems, problem='; '.join(problems))


def parse_pressure(message: Any, parameters: SensorParameters) -> PressureSample:
    """
    Convert a sensor_msgs/FluidPressure with gauge pressure into depth.

    :param message: pressure message.
    :param parameters: water density, gravity and range of the sensor.
    """
    pressure = float(message.fluid_pressure)
    weight = parameters.water_density * parameters.gravity
    if not math.isfinite(pressure):
        depth, problem = math.nan, 'pressure is not finite'
    elif pressure >= parameters.pressure_max:
        depth, problem = math.nan, f'reading is clipped at the sensor limit {pressure:.0f} Pa'
    else:
        depth, problem = pressure / weight, ''
    return PressureSample(
        stamp_to_seconds(message.header.stamp), pressure, depth,
        float(message.variance) / weight ** 2, valid=not problem, problem=problem)


def parse_dvl(message: Any, parameters: SensorParameters) -> DvlSample:
    """
    Convert a stonefish_ros2/DVL.

    :param message: DVL message; the velocity is in the axes of the sensor.
    :param parameters: mounting angles.
    """
    velocity = _vector(message.velocity)
    covariance = np.asarray(message.velocity_covariance, dtype=float).reshape(3, 3)
    altitude = float(message.altitude)
    bottom_lock = math.isfinite(altitude) and altitude >= 0.0
    if not bottom_lock:
        altitude, problem = math.nan, 'no bottom lock'
    elif covariance[0, 0] < 0.0:
        problem = 'velocity is marked as not measured'
    elif not np.isfinite(velocity).all():
        problem = 'velocity is not finite'
    else:
        problem = ''
    if problem:
        velocity = np.full(3, math.nan)
    rotation = _mount_matrix(parameters.dvl_mount_rpy_deg)
    return DvlSample(
        stamp_to_seconds(message.header.stamp), _constant(rotation @ velocity),
        _constant(rotation @ covariance @ rotation.T), altitude, bottom_lock,
        valid=not problem, problem=problem)


def parse_altitude(message: Any) -> AltitudeSample:
    """Convert a sensor_msgs/Range; -1 (or any negative value) means no bottom lock."""
    altitude = float(message.range)
    low, high = float(message.min_range), float(message.max_range)
    margin = 1e-6
    if not math.isfinite(altitude) or altitude < 0.0:
        problem = 'no bottom lock'
    elif not low - margin <= altitude <= high + margin:
        problem = f'{altitude:.2f} m is outside the range {low:.2f} to {high:.2f} m'
    else:
        problem = ''
    return AltitudeSample(
        stamp_to_seconds(message.header.stamp), math.nan if problem else altitude, low, high,
        valid=not problem, problem=problem)


def parse_pipeline_pose(message: Any) -> PipelinePoseSample:
    """Convert the geometry_msgs/PoseWithCovarianceStamped of auv_perception (body frame)."""
    position = _vector(message.pose.pose.position)
    quaternion = _quaternion(message.pose.pose.orientation)
    covariance = np.asarray(message.pose.covariance, dtype=float).reshape(6, 6)
    if not np.isfinite(position).all():
        problem = 'position is not finite'
    elif not _is_unit(quaternion):
        problem = 'orientation is not a unit quaternion'
    else:
        problem = ''
        quaternion = quaternion / np.linalg.norm(quaternion)
    if problem:
        position, quaternion = np.full(3, math.nan), np.full(4, math.nan)
    return PipelinePoseSample(
        stamp_to_seconds(message.header.stamp), _constant(position), _constant(quaternion),
        _constant(covariance), valid=not problem, problem=problem)


def parse_pipeline_centerline(message: Any) -> PipelineCenterlineSample:
    """Convert the geometry_msgs/PolygonStamped of auv_perception (normalised image points)."""
    points = np.array([[point.x, point.y] for point in message.polygon.points],
                      dtype=float).reshape(-1, 2)
    if len(points) < 2:
        problem = 'fewer than two points'
    elif not np.isfinite(points).all():
        problem = 'points are not finite'
    else:
        problem = ''
    if problem:
        points = np.empty((0, 2))
    return PipelineCenterlineSample(
        stamp_to_seconds(message.header.stamp), _constant(points),
        valid=not problem, problem=problem)


# ------------------------------------------------------------------------- newest value and age
@dataclass(frozen=True)
class SensorSnapshot:
    """Newest sample of every input at one moment; None = nothing was received yet."""

    stamp: float
    """ROS time of the snapshot [s]."""
    imu: ImuSample | None = None
    """Newest IMU sample."""
    pressure: PressureSample | None = None
    """Newest pressure sample."""
    dvl: DvlSample | None = None
    """Newest DVL sample."""
    altitude: AltitudeSample | None = None
    """Newest altitude sample."""
    pipeline_pose: PipelinePoseSample | None = None
    """Newest pipeline pose of auv_perception."""
    pipeline_centerline: PipelineCenterlineSample | None = None
    """Newest pipeline centre line of auv_perception."""
    fresh: frozenset[str] = frozenset()
    """Names of the inputs that are not older than their timeout."""

    def usable(self, name: str) -> bool:
        """Return True when the sample of this input is fresh and valid."""
        sample = getattr(self, name)
        return name in self.fresh and sample is not None and sample.valid


@dataclass
class _Channel:
    """Book-keeping of one input."""

    timeout: float
    sample: Any = None
    received: int = 0
    rejected: int = 0
    last: float = -math.inf
    period: float = math.nan
    latency: float = 0.0


class SensorProcessor:
    """
    Parse incoming messages and remember the newest sample and the age of every input.

    `now` is always the ROS time in seconds, the same clock as the stamps in the messages.  The
    age of a sample counts from its stamp: a measurement that was delayed on its way, for example
    by a slow image processing, is not fresh either.

    Late and repeated messages are dropped: the stamps of the accepted samples of one input rise
    strictly.  The only exception is a clock that jumps back by more than CLOCK_RESTART (a
    recording that starts again); such a sample is accepted.
    """

    def __init__(self, parameters: SensorParameters) -> None:
        """
        Start without any sample.

        :param parameters: settings of the sensor input.
        """
        self.parameters = parameters
        self._channels = {name: _Channel(timeout)
                          for name, timeout in parameters.timeouts().items()}

    def on_imu(self, message: Any, now: float) -> ImuSample | None:
        """Take a sensor_msgs/Imu; return the sample or None when it was dropped."""
        return self._store(IMU, parse_imu(message, self.parameters), now)

    def on_pressure(self, message: Any, now: float) -> PressureSample | None:
        """Take a sensor_msgs/FluidPressure; return the sample or None when it was dropped."""
        return self._store(PRESSURE, parse_pressure(message, self.parameters), now)

    def on_dvl(self, message: Any, now: float) -> DvlSample | None:
        """Take a stonefish_ros2/DVL; return the sample or None when it was dropped."""
        return self._store(DVL, parse_dvl(message, self.parameters), now)

    def on_altitude(self, message: Any, now: float) -> AltitudeSample | None:
        """Take a sensor_msgs/Range; return the sample or None when it was dropped."""
        return self._store(ALTITUDE, parse_altitude(message), now)

    def on_pipeline_pose(self, message: Any, now: float) -> PipelinePoseSample | None:
        """Take the pipeline pose; return the sample or None when it was dropped."""
        return self._store(PIPELINE_POSE, parse_pipeline_pose(message), now)

    def on_pipeline_centerline(self, message: Any, now: float) -> PipelineCenterlineSample | None:
        """Take the pipeline centre line; return the sample or None when it was dropped."""
        return self._store(PIPELINE_CENTERLINE, parse_pipeline_centerline(message), now)

    def _store(self, name: str, sample: Any, now: float) -> Any:
        """Keep a sample when its stamp is newer than the previous one."""
        channel = self._channels[name]
        channel.received += 1
        if channel.sample is not None:
            behind = channel.sample.stamp - sample.stamp
            if 0.0 <= behind <= CLOCK_RESTART:
                channel.rejected += 1
                return None
        interval = now - channel.last
        if 0.0 < interval < math.inf:
            smooth = 0.1 if math.isfinite(channel.period) else 1.0
            previous = channel.period if math.isfinite(channel.period) else 0.0
            channel.period = previous + smooth * (interval - previous)
        channel.sample = sample
        channel.last = now
        channel.latency = now - sample.stamp
        return sample

    def age(self, name: str, now: float) -> float:
        """
        Return the age of the newest sample of an input [s].

        Counted from the stamp, or from the reception when that is longer ago (a sender whose
        clock is ahead).  Infinity when nothing was received yet or the clock was set back.
        """
        channel = self._channels[name]
        waiting = now - channel.last
        if channel.sample is None or waiting < -1e-3:
            return math.inf
        return max(waiting, now - channel.sample.stamp)

    def is_fresh(self, name: str, now: float) -> bool:
        """Return True when the newest sample is not older than the timeout of this input."""
        return self.age(name, now) <= self._channels[name].timeout

    def missing(self, now: float) -> list[str]:
        """Return the vehicle sensors that are silent at the moment."""
        return [name for name in VEHICLE_SENSORS if not self.is_fresh(name, now)]

    def snapshot(self, now: float) -> SensorSnapshot:
        """Return the newest sample of every input together with its freshness."""
        samples: Mapping[str, Any] = {
            name: channel.sample for name, channel in self._channels.items()}
        fresh = frozenset(name for name in self._channels if self.is_fresh(name, now))
        return SensorSnapshot(now, fresh=fresh, **samples)

    def entries(self, prefix: str, now: float) -> list[StatusEntry]:
        """
        Describe every input for the status topic.

        :param prefix: text in front of the input names, for example `navigation/input/`.
        :param now: ROS time [s].
        """
        result = []
        for name, channel in self._channels.items():
            required = name in VEHICLE_SENSORS
            age = self.age(name, now)
            fresh = self.is_fresh(name, now)
            if channel.sample is None:
                level = Level.WARN if required else Level.OK
                text = 'nothing received yet'
            elif not fresh and now - channel.last > channel.timeout:
                level = Level.STALE if required else Level.WARN
                text = f'silent for {now - channel.last:.1f} s'
            elif abs(channel.latency) > LATENCY_WARNING:
                level = Level.WARN if fresh else Level.STALE
                text = (f'stamp differs from the clock of this node by {channel.latency:.1f} s: '
                        'check use_sim_time and the clocks of the computers')
            elif not fresh:
                level, text = Level.STALE, f'arrives {channel.latency:.2f} s late'
            elif not channel.sample.valid:
                level, text = Level.WARN, channel.sample.problem
            else:
                level, text = Level.OK, 'receiving'
            values: dict[str, Any] = {'received': channel.received, 'dropped': channel.rejected}
            if channel.sample is not None:
                values['age_s'] = f'{age:.3f}'
                values['latency_s'] = f'{channel.latency:.3f}'
            if math.isfinite(channel.period) and channel.period > 0.0:
                values['rate_hz'] = f'{1.0 / channel.period:.1f}'
            result.append(StatusEntry(prefix + name, level, text, values))
        return result
