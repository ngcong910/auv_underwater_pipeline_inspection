"""
Following the pipeline: SKELETON, to be written by the student.

navigation_node runs this module in the mode AUTO while the mission logic asks for
GuidanceModule.PIPELINE_FOLLOWING.
"""

from __future__ import annotations

from dataclasses import dataclass

from auv_navigation.interfaces import GuidanceResult, StateEstimate
from auv_navigation.sensor_processing import SensorSnapshot


@dataclass(frozen=True)
class PipelineFollowingParameters:
    """
    Settings, ROS parameters `pipeline_following.*`.

    Fields may be added or changed: navigation_node declares one ROS parameter for every field.
    The numbers are starting points for the simulation (assumptions), not tuned values.
    """

    enabled: bool = True
    """False = navigation_node never calls this module."""
    speed: float = 0.3
    """Speed along the pipeline [m/s] (assumption)."""
    inspection_speed: float = 0.1
    """Speed along the pipeline in the mission state INSPECTION [m/s] (assumption)."""
    distance: float = 1.3
    """Wanted distance between the camera and the pipe surface [m] (assumption)."""
    min_altitude: float = 0.6
    """Smallest height above the bottom [m] (assumption)."""
    max_sway: float = 0.2
    """Limit of the sideways command [m/s] (assumption)."""
    max_yaw_rate: float = 0.3
    """Limit of the turning command [rad/s] (assumption)."""


class PipelineFollowing:
    """
    Keep the pipeline in view, move along it and keep the wanted distance.

    TODO(student): write `start` and `update`.  A correct implementation must handle

    - measurements that arrive late and at a lower rate than the control step,
    - gaps: buried sections, turbid water, a pipeline at the border of the image,
    - bends of the pipeline and the direction of travel (the pipe looks the same both ways),
    - sideways water current,
    - the camera looks forward and down: what it sees is still in front of the vehicle,
    - limits of the commands and of the height above the bottom,
    - the end of the pipeline.
    """

    def __init__(self, parameters: PipelineFollowingParameters) -> None:
        """
        Keep the settings.

        :param parameters: settings of the guidance.
        """
        self.parameters = parameters

    def start(self, now: float, estimate: StateEstimate | None) -> None:
        """
        Begin to follow; called each time the module becomes active.

        :param now: ROS time [s].
        :param estimate: state of the vehicle, None when there is no estimate.
        """
        raise NotImplementedError('TODO(student): PipelineFollowing.start')

    def update(self, now: float, estimate: StateEstimate | None,
               sensors: SensorSnapshot) -> GuidanceResult:
        """
        Compute one step, called at the rate of the node (20 Hz).

        :param now: ROS time [s].
        :param estimate: state of the vehicle, None when there is no estimate.
        :param sensors: newest sensor samples; `pipeline_pose` and `pipeline_centerline` are the
            measurements of auv_perception.  Check `sensors.usable(name)` before using a sample.
        :return: RUNNING with a command (body frame, m/s and rad/s), SUCCEEDED at the end of the
            pipeline, FAILED when the pipeline has been lost.
        """
        raise NotImplementedError('TODO(student): PipelineFollowing.update')
