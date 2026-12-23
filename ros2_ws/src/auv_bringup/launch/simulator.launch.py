"""
Start the simulator alone: no control, the vehicle floats like a real one that is switched off.

ros2 launch auv_bringup simulator.launch.py
ros2 launch auv_bringup simulator.launch.py headless:=true current:=cross_flow

With a moving current environment_node is started as well, because Stonefish keeps all currents
switched off until somebody calls its service.
"""

from auv_bringup.launch_support import environment_node, simulator_arguments, start_simulator
from launch import LaunchContext, LaunchDescription
from launch.actions import OpaqueFunction


def setup(context: LaunchContext) -> list:
    """Start the simulator, the fixed sensor frames and the current."""
    scene, simulator = start_simulator(context)
    return simulator if scene.still_water else [*simulator, environment_node(scene)]


def generate_launch_description() -> LaunchDescription:
    """Return the launch description."""
    return LaunchDescription([*simulator_arguments(), OpaqueFunction(function=setup)])
