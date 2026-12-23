"""
Tests of the launch files, run only where ROS 2 is installed.

The files are evaluated like `ros2 launch` does it, but no process is started.
"""

import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from auv_bringup import scenario
import small_repository

try:
    from ament_index_python.packages import get_package_share_directory, PackageNotFoundError
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument, ExecuteProcess
    from launch_ros.actions import Node
    get_package_share_directory('auv_bringup')
    MISSING = ''
except ImportError as error:
    MISSING = f'ROS 2 is not installed: {error}'
except PackageNotFoundError:
    MISSING = 'the workspace is not built or not sourced'

LAUNCH = Path(__file__).resolve().parents[1] / 'launch'


@unittest.skipIf(MISSING, MISSING)
@unittest.skipUnless(small_repository.available(), 'the folder simulation is missing')
class TestLaunchFiles(unittest.TestCase):
    """Processes started by every launch file."""

    @classmethod
    def setUpClass(cls):
        """Use a small copy of the repository, the real pipeline files may not exist yet."""
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = small_repository.build(Path(folder.name) / 'repository')
        environment = mock.patch.dict(os.environ, {scenario.ENV_ROOT: str(cls.root)})
        environment.start()
        cls.addClassCleanup(environment.stop)

    def evaluate(self, name, **arguments):
        """Return the processes a launch file would start."""
        spec = importlib.util.spec_from_file_location('launch_file', LAUNCH / name)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        context = LaunchContext()
        context.launch_configurations.update(arguments)
        actions = []
        for entity in module.generate_launch_description().entities:
            result = entity.execute(context)
            if not isinstance(entity, DeclareLaunchArgument):
                actions += result
        return [action for action in actions if isinstance(action, ExecuteProcess)]

    def programs(self, name, **arguments):
        """Return the names of the nodes a launch file would start."""
        return [node.node_executable for node in self.evaluate(name, **arguments)
                if isinstance(node, Node)]

    def test_simulator(self):
        """The simulator and the sensor frames, a moving current, but nothing that controls."""
        names = self.programs('simulator.launch.py')
        self.assertEqual(names[0], 'stonefish_simulator')
        self.assertEqual(set(names[1:]), {'static_transform_publisher'})
        names = self.programs('simulator.launch.py', current='cross_flow')
        self.assertEqual(set(names[1:]), {'static_transform_publisher', 'environment_node'})
        names = self.programs('simulator.launch.py', headless='true')
        self.assertEqual(names[0], 'stonefish_simulator_nogpu')

    def test_manual_and_autonomous(self):
        """The autonomous mode adds exactly navigation and perception."""
        manual = self.programs('manual.launch.py', headless='true')
        for name in ('environment_node', 'control_node', 'dataset_recorder'):
            self.assertIn(name, manual)
        autonomous = self.programs('autonomous.launch.py', headless='true')
        self.assertEqual(sorted(autonomous),
                         sorted([*manual, 'navigation_node', 'perception_node']))

    def test_wrong_arguments(self):
        """Values the simulator would silently change are refused."""
        for arguments in ({'quality': 'minimal'}, {'headless': 'yes'}, {'water': 'soup'},
                          {'width': 'wide'}):
            with self.assertRaises(RuntimeError):
                self.evaluate('simulator.launch.py', **arguments)

    def test_survey(self):
        """One process, no node."""
        processes = self.evaluate('survey.launch.py', dry_run='true')
        self.assertEqual(len(processes), 1)
        self.assertNotIsInstance(processes[0], Node)


if __name__ == '__main__':
    unittest.main(argv=sys.argv)
