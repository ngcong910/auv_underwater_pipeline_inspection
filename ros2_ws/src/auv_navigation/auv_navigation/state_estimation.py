"""
State estimator: SKELETON, to be written by the student.

navigation_node passes every accepted sensor sample to the estimator in the order of arrival and
asks for an estimate at the rate of its timer.  The answer is published as
/auv/navigation/odometry; as long as the estimator is missing nothing is published there.
"""

from __future__ import annotations

from dataclasses import dataclass

from auv_navigation.interfaces import StateEstimate
from auv_navigation.sensor_processing import (
    AltitudeSample, DvlSample, ImuSample, PressureSample)


@dataclass(frozen=True)
class StateEstimatorParameters:
    """
    Settings, ROS parameters `state_estimation.*`.

    Fields may be added or changed: navigation_node declares one ROS parameter for every field.
    The mounting points are copies of simulation/vehicles/auv_white/vehicle.yaml and have not been
    measured on the real robot.
    """

    enabled: bool = True
    """False = navigation_node never calls the estimator."""
    imu_position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Place of the IMU in the body frame [m] (assumption)."""
    pressure_position: tuple[float, float, float] = (-0.20, 0.0, 0.0)
    """Place of the pressure sensor in the body frame [m] (assumption)."""
    dvl_position: tuple[float, float, float] = (-0.10, 0.0, 0.095)
    """Place of the DVL in the body frame [m] (assumption)."""
    initial_position_ned: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Assumed position of the vehicle at the start (north, east, down) [m].  No sensor of the
    vehicle measures north and east, so the estimate can only be relative to this point."""


class StateEstimator:
    """
    Estimate position, attitude and velocity of the vehicle from its own sensors.

    TODO(student): write all methods.  A correct implementation must handle

    - the four sensors have different rates and arrive in any order,
    - samples with `valid == False`: their numbers are NaN,
    - a sensor that is silent for some time (DVL without bottom lock, a cable that failed),
    - the sensors are not mounted at the body origin,
    - noise of all sensors and the slow yaw drift of the IMU,
    - headings that wrap at +-180 deg,
    - a clock that jumps back (a recording that starts again),
    - the time before the first sample of every sensor,
    - covariances that show honestly how uncertain the estimate is.

    The true pose from the simulator is not an input of the vehicle.  It may only be compared with
    the estimate afterwards, in an evaluation tool.
    """

    def __init__(self, parameters: StateEstimatorParameters) -> None:
        """
        Keep the settings; the node calls `reset` before the first sample.

        :param parameters: settings of the estimator.
        """
        self.parameters = parameters

    def reset(self) -> None:
        """Forget all samples and start again at `initial_position_ned`."""
        raise NotImplementedError('TODO(student): StateEstimator.reset')

    def add_imu(self, sample: ImuSample) -> None:
        """
        Use one IMU sample, nominally 100 times per second.

        :param sample: attitude body -> NED, body rates [rad/s], specific force [m/s^2] and their
            covariances.
        """
        raise NotImplementedError('TODO(student): StateEstimator.add_imu')

    def add_pressure(self, sample: PressureSample) -> None:
        """
        Use one pressure sample, nominally 20 times per second.

        :param sample: depth of the pressure sensor [m] and its variance [m^2].
        """
        raise NotImplementedError('TODO(student): StateEstimator.add_pressure')

    def add_dvl(self, sample: DvlSample) -> None:
        """
        Use one DVL sample, nominally 10 times per second.

        :param sample: velocity of the DVL over the ground in body axes [m/s] and its covariance.
        """
        raise NotImplementedError('TODO(student): StateEstimator.add_dvl')

    def add_altitude(self, sample: AltitudeSample) -> None:
        """
        Use one altitude sample, nominally 10 times per second.

        :param sample: distance to the bottom along the sensor axis [m].
        """
        raise NotImplementedError('TODO(student): StateEstimator.add_altitude')

    def estimate(self, stamp: float) -> StateEstimate | None:
        """
        Return the state of the vehicle at a point in time.

        :param stamp: ROS time [s], a little later than the newest sample.
        :return: estimate for this time, or None as long as the sensors do not allow one.  The
            node checks shapes, finite numbers and the length of the quaternion.
        """
        raise NotImplementedError('TODO(student): StateEstimator.estimate')
