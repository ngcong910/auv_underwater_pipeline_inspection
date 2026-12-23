"""
Search for the pipeline: SKELETON, to be written by the student.

navigation_node runs this module in the mode AUTO while the mission logic asks for
GuidanceModule.PIPELINE_SEARCH.
"""

from __future__ import annotations

from dataclasses import dataclass

from auv_navigation.interfaces import GuidanceResult, StateEstimate
from auv_navigation.sensor_processing import SensorSnapshot


@dataclass(frozen=True)
class PipelineSearchParameters:
    """
    Settings, ROS parameters `pipeline_search.*`.

    Fields may be added or changed: navigation_node declares one ROS parameter for every field.
    The numbers are starting points for the simulation (assumptions), not tuned values.
    """

    enabled: bool = True
    """False = navigation_node never calls this module."""
    speed: float = 0.3
    """Speed over ground during the search [m/s] (assumption)."""
    altitude: float = 1.5
    """Height above the bottom during the search [m] (assumption)."""
    max_distance: float = 30.0
    """Largest distance from the point where the search started [m] (assumption)."""
    time_limit_s: float = 300.0
    """Longest duration of one search [s] (assumption)."""


class PipelineSearch:
    """
    Move the vehicle so that its camera covers the bottom until the pipeline comes into view.

    TODO(student): choose a search pattern and write `start` and `update`.  A correct
    implementation must handle

    - the pipeline may lie in any direction, the start position and heading are not known,
    - water current and the drift of the position estimate,
    - no state estimate or no bottom lock for some time,
    - keeping a safe distance to the bottom,
    - one wrong detection of the camera must not end the search,
    - an end: distance and time are limited, the search then fails.
    """

    def __init__(self, parameters: PipelineSearchParameters) -> None:
        """
        Keep the settings.

        :param parameters: settings of the search.
        """
        self.parameters = parameters

    def start(self, now: float, estimate: StateEstimate | None) -> None:
        """
        Begin a new search; called each time the module becomes active.

        :param now: ROS time [s].
        :param estimate: state of the vehicle, None when there is no estimate.
        """
        raise NotImplementedError('TODO(student): PipelineSearch.start')

    def update(self, now: float, estimate: StateEstimate | None,
               sensors: SensorSnapshot) -> GuidanceResult:
        """
        Compute one step, called at the rate of the node (20 Hz).

        :param now: ROS time [s].
        :param estimate: state of the vehicle, None when there is no estimate.
        :param sensors: newest sensor samples; `pipeline_pose` and `pipeline_centerline` are the
            measurements of auv_perception.  Check `sensors.usable(name)` before using a sample.
        :return: RUNNING with a command (body frame, m/s and rad/s), SUCCEEDED when the pipeline
            has been found, FAILED when the limits are reached.
        """
        raise NotImplementedError('TODO(student): PipelineSearch.update')
