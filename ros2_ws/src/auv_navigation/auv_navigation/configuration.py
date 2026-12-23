"""
Parameters of navigation_node: one dataclass per group of config/navigation.yaml.

A new field in one of the dataclasses is automatically a new ROS parameter `<group>.<field>`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from auv_navigation.mission_fsm import MissionParameters
from auv_navigation.node_support import require
from auv_navigation.pipeline_following import PipelineFollowingParameters
from auv_navigation.pipeline_search import PipelineSearchParameters
from auv_navigation.sensor_processing import SensorParameters
from auv_navigation.state_estimation import StateEstimatorParameters
from auv_navigation.waypoint_navigation import WaypointParameters


@dataclass(frozen=True)
class NodeParameters:
    """Settings of navigation_node itself."""

    rate_hz: float = 20.0
    """Rate of estimator output, mission logic and guidance [Hz].  control_node ignores a command
    that is older than its watchdog, so do not go below about 5 Hz."""
    status_rate_hz: float = 2.0
    """Rate of the mission state and the status topic [Hz]."""
    mode_timeout_s: float = 2.0
    """Age at which the last operating mode counts as IDLE [s], 0 = never.  Keep it equal to the
    value of control_node, otherwise a guidance module runs on although nobody listens."""

    def __post_init__(self) -> None:
        """Refuse rates that cannot work."""
        require(1.0 <= self.rate_hz <= 200.0, 'parameter rate_hz must be between 1 and 200')
        require(0.1 <= self.status_rate_hz <= self.rate_hz,
                'parameter status_rate_hz must be between 0.1 and rate_hz')
        require(self.mode_timeout_s >= 0.0, 'parameter mode_timeout_s must not be negative')


GROUPS: Mapping[str, type] = {
    '': NodeParameters,
    'sensors': SensorParameters,
    'state_estimation': StateEstimatorParameters,
    'mission': MissionParameters,
    'pipeline_search': PipelineSearchParameters,
    'pipeline_following': PipelineFollowingParameters,
    'waypoint_navigation': WaypointParameters,
}
"""Group in the YAML file -> dataclass."""
