"""
Building blocks shared by the launch files.

Every launch file declares `simulator_arguments()` and calls `start_simulator(context)`; the rest
are the nodes that belong to its operating mode.  The defaults of all launch arguments are in
config/simulation.yaml and config/sensors.yaml.
"""

from __future__ import annotations

import os
from pathlib import Path
import shlex
from typing import Any

from ament_index_python.packages import get_package_share_directory
from auv_bringup import scenario
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, LogInfo, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import yaml

SWITCH = ['true', 'false']

# Name -> (description, allowed values)
ARGUMENTS: dict[str, tuple[str, list[str] | None]] = {
    'scenario': ('development (30 m) or pipeline_1000m (1 km)', None),
    'water': ('water profile, empty = default of the scenario', None),
    'lighting': ('light profile, empty = default of the scenario', None),
    'current': ('current profile, empty = default of the scenario', None),
    'deployment': ('start pose of the vehicle, empty = default of the scenario', None),
    'sensors': ('sensor profile, empty = default of the scenario', None),
    'overrides': ('changes of single values: "group.key=value; group.key=value"', None),
    'headless': ('true = no window, no camera, no graphics card', SWITCH),
    'quality': ('quality of the graphics', list(scenario.QUALITIES)),
    'width': ('width of the window [px], does not change the camera image', None),
    'height': ('height of the window [px]', None),
    'rate': ('physics steps per second', None),
    'tex_compress': ('0 = off, 1 = compress colour textures, 2 = all', ['0', '1', '2']),
    'tex_dedup': ('load a texture used several times only once', SWITCH),
    'tex_lazy': ('load only the textures that are used', SWITCH),
    'tex_max': ('longest side of a texture [px], 0 = no limit', None),
    'prime': ('use the NVIDIA card of a laptop with two graphics chips', ['auto', *SWITCH]),
}


def package_config(package: str, name: str) -> str:
    """Return the path of an installed configuration file."""
    return str(Path(get_package_share_directory(package)) / 'config' / name)


def read_config(name: str) -> dict[str, Any]:
    """Read a YAML file from config/ of this package."""
    return yaml.safe_load(Path(package_config('auv_bringup', name)).read_text(encoding='utf-8'))


def argument_text(value: Any) -> str:
    """Write a YAML value the way it is typed on the command line."""
    if isinstance(value, bool):
        return 'true' if value else 'false'
    return '' if value is None else str(value)


def ros_parameters(values: dict[str, Any]) -> dict[str, Any]:
    """Prepare a parameter dictionary: launch_ros would turn the text "1" into a number."""
    return {name: ParameterValue(value, value_type=str) if isinstance(value, str) else value
            for name, value in values.items()}


def simulator_arguments() -> list[DeclareLaunchArgument]:
    """
    Return the launch arguments of the simulator.

    The defaults come from the YAML files; a texture variable that is already set in the terminal
    replaces its default.
    """
    defaults = read_config('simulation.yaml')
    defaults['sensors'] = read_config('sensors.yaml')['profile']
    defaults.update(scenario.texture_defaults(os.environ))
    return [DeclareLaunchArgument(name, default_value=argument_text(defaults[name]),
                                  description=description, choices=choices)
            for name, (description, choices) in ARGUMENTS.items()]


def start_simulator(context: LaunchContext) -> tuple[scenario.Scene, list[Any]]:
    """
    Compose the scenario and start the simulator.

    :param context: launch context in which `simulator_arguments()` have been declared.
    :return: the scene and the launch actions.
    """
    value = {name: LaunchConfiguration(name).perform(context) for name in ARGUMENTS}
    headless = value['headless'] == 'true'
    overrides = scenario.sensor_overrides(read_config('sensors.yaml')['overrides'], headless)
    try:
        scene = scenario.compose_scene(
            value['scenario'], {kind: value[kind] for kind in scenario.PROFILES}, headless,
            overrides + scenario.split_overrides(value['overrides']))
        program, arguments = scenario.simulator_command(
            scene, headless, float(value['rate']), int(value['width']), int(value['height']),
            value['quality'])
        environment = {
            **scenario.graphics_environment(scenario.project_root(), value['prime']),
            **scenario.texture_environment(
                int(value['tex_compress']), int(value['tex_max']), value['tex_lazy'] == 'true',
                value['tex_dedup'] == 'true')}
    except (scenario.ScenarioError, ValueError) as error:
        raise RuntimeError(f'cannot start the simulator: {error}') from error
    environment['STONEFISH_VIEW_CENTER'] = ' '.join(f'{x:.2f}' for x in scene.vehicle_position)
    simulator = Node(
        package='stonefish_ros2',
        executable=program,
        namespace='auv',  # the services become /auv/enable_currents, /auv/respawn_robot, ...
        name='stonefish_simulator',
        output='screen',
        emulate_tty=True,
        arguments=arguments,
        # The simulator always calls the picture image_color.
        remappings=[('/auv/sensors/camera/image_color', '/auv/sensors/camera/image_raw')],
        additional_env=environment,
        on_exit=Shutdown(reason='the simulator has ended'),
    )
    names = ', '.join(f'{kind} {name}' for kind, name in scene.profiles.items())
    notes = LogInfo(msg=f'scenario {scene.name}: {names}\ncomposed file: {scene.file}')
    return scene, [notes, simulator, *static_frames(scene)]


def static_frames(scene: scenario.Scene) -> list[Node]:
    """Return one publisher per fixed transform from the body frame to a sensor."""
    nodes = []
    for frame in scene.frames:
        values = zip(('--x', '--y', '--z', '--roll', '--pitch', '--yaw'), (*frame.xyz, *frame.rpy))
        nodes.append(Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='tf_' + frame.child.replace('/', '_'),
            arguments=[*(text for name, value in values for text in (name, f'{value:.9g}')),
                       '--frame-id', frame.parent, '--child-frame-id', frame.child],
        ))
    return nodes


def environment_node(scene: scenario.Scene) -> Node:
    """Return the node that switches the water current on and moves it."""
    return Node(
        package='auv_bringup', executable='environment_node', output='screen',
        parameters=[ros_parameters({'profile_file': str(scene.current_file),
                                    'pipeline_heading_deg': scene.pipeline_heading_deg})])


def control_node() -> Node:
    """Return the only node that drives the thrusters."""
    return Node(package='auv_control', executable='control_node', output='screen',
                parameters=[package_config('auv_control', 'controllers.yaml')])


def navigation_node(mission: dict[str, Any]) -> Node:
    """
    Return the navigation node.

    :param mission: ROS parameters from config/mission.yaml; they replace the values of
        config/navigation.yaml in auv_navigation.
    """
    return Node(package='auv_navigation', executable='navigation_node', output='screen',
                parameters=[package_config('auv_navigation', 'navigation.yaml'),
                            ros_parameters(mission)])


def perception_node() -> Node:
    """Return the perception node."""
    return Node(package='auv_perception', executable='perception_node', output='screen',
                parameters=[package_config('auv_perception', 'perception.yaml')])


def dataset_recorder(scene: scenario.Scene) -> Node:
    """Return the recorder of poses and live images; it notes the conditions of this run."""
    conditions = {f'recorder.{kind}': scene.profiles[kind]
                  for kind in ('deployment', 'water', 'lighting', 'current')}
    return Node(package='auv_perception', executable='dataset_recorder', output='screen',
                parameters=[package_config('auv_perception', 'perception.yaml'),
                            ros_parameters({'recorder.scenario': scene.name, **conditions})])


def keyboard_hint() -> LogInfo:
    """Return the message that explains how to drive."""
    setup = scenario.project_root() / 'ros2_ws' / 'install' / 'setup.bash'
    return LogInfo(msg='keyboard control, in a second terminal:\n'
                       f'  source {shlex.quote(str(setup))}\n'
                       '  ros2 run auv_control keyboard_teleop')
