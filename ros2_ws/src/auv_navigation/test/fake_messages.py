"""Plain objects with the same fields as the ROS messages, so that the tests need no ROS."""

from __future__ import annotations

import math
from types import SimpleNamespace

from auv_navigation import frames


def header(stamp: float) -> SimpleNamespace:
    """Build a std_msgs/Header."""
    seconds = math.floor(stamp)
    return SimpleNamespace(
        stamp=SimpleNamespace(sec=seconds, nanosec=round((stamp - seconds) * 1e9)), frame_id='')


def vector(values) -> SimpleNamespace:
    """Build a geometry_msgs/Vector3 or Point."""
    x, y, z = values
    return SimpleNamespace(x=x, y=y, z=z)


def quaternion(values) -> SimpleNamespace:
    """Build a geometry_msgs/Quaternion."""
    x, y, z, w = values
    return SimpleNamespace(x=x, y=y, z=z, w=w)


def diagonal(value: float) -> list[float]:
    """Return a 3x3 covariance, row by row."""
    return [value, 0.0, 0.0, 0.0, value, 0.0, 0.0, 0.0, value]


def imu(stamp=1.0, rpy=(0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0), force=(0.0, 0.0, -9.81),
        orientation=None) -> SimpleNamespace:
    """Build a sensor_msgs/Imu like the simulator sends it."""
    if orientation is None:
        orientation = frames.rpy_to_quaternion(*rpy)
    return SimpleNamespace(
        header=header(stamp), orientation=quaternion(orientation),
        orientation_covariance=diagonal(1e-6), angular_velocity=vector(rates),
        angular_velocity_covariance=diagonal(1e-8), linear_acceleration=vector(force),
        linear_acceleration_covariance=diagonal(4e-4))


def pressure(value: float, stamp=1.0, variance=400.0) -> SimpleNamespace:
    """Build a sensor_msgs/FluidPressure."""
    return SimpleNamespace(header=header(stamp), fluid_pressure=value, variance=variance)


def dvl(velocity=(0.0, 0.0, 0.0), altitude=2.0, stamp=1.0, variance=2.25e-6) -> SimpleNamespace:
    """Build a stonefish_ros2/DVL."""
    return SimpleNamespace(header=header(stamp), velocity=vector(velocity),
                           velocity_covariance=diagonal(variance), altitude=altitude, beams=[])


def altitude(value: float, stamp=1.0, low=0.05, high=50.0) -> SimpleNamespace:
    """Build a sensor_msgs/Range."""
    return SimpleNamespace(header=header(stamp), range=value, min_range=low, max_range=high)


def pipeline_pose(position=(1.0, 0.0, 1.0), orientation=(0.0, 0.0, 0.0, 1.0),
                  stamp=1.0) -> SimpleNamespace:
    """Build a geometry_msgs/PoseWithCovarianceStamped."""
    pose = SimpleNamespace(position=vector(position), orientation=quaternion(orientation))
    return SimpleNamespace(
        header=header(stamp), pose=SimpleNamespace(pose=pose, covariance=[0.0] * 36))


def centerline(points, stamp=1.0) -> SimpleNamespace:
    """Build a geometry_msgs/PolygonStamped."""
    corners = [vector((x, y, 0.0)) for x, y in points]
    return SimpleNamespace(header=header(stamp), polygon=SimpleNamespace(points=corners))
