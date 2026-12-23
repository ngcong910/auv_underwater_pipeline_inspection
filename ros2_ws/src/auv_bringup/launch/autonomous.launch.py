"""
Autonomous mission: everything of the manual mode plus navigation and perception.

ros2 launch auv_bringup autonomous.launch.py

The vehicle does not move until the operator selects AUTO: start the keyboard node in a second
terminal and press M.  Settings of the mission are in config/mission.yaml.
"""

from auv_bringup.launch_support import (control_node, dataset_recorder, environment_node,
                                        keyboard_hint, navigation_node, perception_node,
                                        read_config, simulator_arguments, start_simulator)
from launch import LaunchContext, LaunchDescription
from launch.actions import OpaqueFunction


def setup(context: LaunchContext) -> list:
    """Start all nodes of the autonomous mode."""
    scene, simulator = start_simulator(context)
    mission = read_config('mission.yaml')['autonomous']['navigation_node']
    return [*simulator, environment_node(scene), control_node(), dataset_recorder(scene),
            navigation_node(mission), perception_node(), keyboard_hint()]


def generate_launch_description() -> LaunchDescription:
    """Return the launch description."""
    return LaunchDescription([*simulator_arguments(), OpaqueFunction(function=setup)])
