"""
Dataset survey: aligned picture pairs (degraded / clear water) at planned camera poses.

ros2 launch auv_bringup survey.launch.py scenario:=development samples:=12 dataset_dir:=/data/try
ros2 launch auv_bringup survey.launch.py pose_log:=~/auv_recordings/live_.../pose_log.csv

This is neither a mission nor a control test.  No robot, no node and no topic is involved: the
capture tool of the simulation places the camera at each pose and takes all pictures while
nothing moves.  The defaults are in the section `survey` of config/mission.yaml.
"""

from auv_bringup.launch_support import argument_text, read_config, SWITCH
from auv_bringup.scenario import (graphics_environment, project_root, ScenarioError,
                                  survey_command)
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, Shutdown
from launch.substitutions import LaunchConfiguration

ARGUMENTS = {
    'plan': ('pose plan (JSON) of simulation/scripts/plan_survey.py', None),
    'pose_log': ('poses recorded by dataset_recorder (CSV)', None),
    'waypoints': ('poses x,y,z,yaw in a CSV file', None),
    'scenario': ('development or pipeline_1000m, not used with plan', None),
    'samples': ('number of poses of the automatic survey', None),
    'seed': ('random seed of the automatic survey', None),
    'dataset_dir': ('folder of the dataset, empty = simulation/dataset', None),
    'limit': ('only the first N poses, empty = all', None),
    'dry_run': ('true = plan and check, take no pictures', SWITCH),
    'options': ('further options of capture_pairs.py, for example "--quality medium"', None),
    'prime': ('use the NVIDIA card of a laptop with two graphics chips', ['auto', *SWITCH]),
}


def setup(context: LaunchContext) -> list:
    """Start the capture pipeline."""
    values = {name: LaunchConfiguration(name).perform(context) for name in ARGUMENTS}
    root = project_root()
    try:
        command = survey_command(root, values)
        environment = graphics_environment(root, values['prime'])
    except ScenarioError as error:
        raise RuntimeError(f'cannot start the survey: {error}') from error
    return [ExecuteProcess(cmd=command, cwd=str(root), additional_env=environment, output='screen',
                           on_exit=Shutdown(reason='the survey has ended'))]


def generate_launch_description() -> LaunchDescription:
    """Return the launch description."""
    defaults = read_config('mission.yaml')['survey']
    arguments = [DeclareLaunchArgument(name, default_value=argument_text(defaults[name]),
                                       description=description, choices=choices)
                 for name, (description, choices) in ARGUMENTS.items()]
    return LaunchDescription([*arguments, OpaqueFunction(function=setup)])
