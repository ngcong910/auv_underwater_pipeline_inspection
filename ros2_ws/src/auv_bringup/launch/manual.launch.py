"""
Manual driving: simulator, water current, control node and dataset recorder.

ros2 launch auv_bringup manual.launch.py water:=turbid current:=cross_flow

The keyboard node needs a terminal of its own: ros2 run auv_control keyboard_teleop
"""

from auv_bringup.launch_support import (control_node, dataset_recorder, environment_node,
                                        keyboard_hint, simulator_arguments, start_simulator)
from launch import LaunchContext, LaunchDescription
from launch.actions import OpaqueFunction


def setup(context: LaunchContext) -> list:
    """Start all nodes of the manual mode."""
    scene, simulator = start_simulator(context)
    return [*simulator, environment_node(scene), control_node(), dataset_recorder(scene),
            keyboard_hint()]


def generate_launch_description() -> LaunchDescription:
    """Return the launch description."""
    return LaunchDescription([*simulator_arguments(), OpaqueFunction(function=setup)])
