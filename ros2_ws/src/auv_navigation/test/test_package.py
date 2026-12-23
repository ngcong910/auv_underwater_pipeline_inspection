"""Checks of the whole package: settings, dependencies and the rules of the project."""

import ast
import dataclasses
from pathlib import Path
import re
import sys
import unittest
import xml.etree.ElementTree as ElementTree

from auv_navigation.configuration import GROUPS, NodeParameters
from auv_navigation.mission_fsm import MissionLogic, MissionParameters
from auv_navigation.node_support import coerce_value, has_open_task
from auv_navigation.pipeline_following import PipelineFollowing, PipelineFollowingParameters
from auv_navigation.pipeline_search import PipelineSearch, PipelineSearchParameters
from auv_navigation.sensor_processing import SensorParameters
from auv_navigation.state_estimation import StateEstimator, StateEstimatorParameters
from auv_navigation.waypoint_navigation import WaypointGuidance, WaypointParameters
import yaml

PACKAGE = Path(__file__).resolve().parents[1]
SOURCES = sorted((PACKAGE / 'auv_navigation').glob('*.py'))
SYSTEM_PACKAGES = {'numpy': 'python3-numpy', 'yaml': 'python3-yaml', 'cv2': 'python3-opencv'}


def find_vehicle_file():
    """Return the path of vehicle.yaml, None outside the complete repository."""
    for folder in PACKAGE.parents:
        path = folder / 'simulation' / 'vehicles' / 'auv_white' / 'vehicle.yaml'
        if path.is_file():
            return path
    return None


class TestSettingsFile(unittest.TestCase):
    """The names and values in config/navigation.yaml."""

    def setUp(self):
        text = (PACKAGE / 'config' / 'navigation.yaml').read_text(encoding='utf-8')
        tree = yaml.safe_load(text)['/**']['ros__parameters']
        self.groups = {name: value for name, value in tree.items() if isinstance(value, dict)}
        self.groups[''] = {name: value for name, value in tree.items()
                           if not isinstance(value, dict)}

    def test_names(self):
        """A misspelled name would be ignored by ROS without a message."""
        self.assertEqual(set(self.groups), set(GROUPS))
        for group, cls in GROUPS.items():
            with self.subTest(group=group):
                self.assertEqual(set(self.groups[group]),
                                 {item.name for item in dataclasses.fields(cls)})

    def test_values(self):
        """All values have the right type and pass the checks of their dataclass."""
        for group, cls in GROUPS.items():
            values = {item.name: coerce_value(f'{group}.{item.name}',
                                              self.groups[group][item.name], item.default)
                      for item in dataclasses.fields(cls)}
            self.assertIsInstance(cls(**values), cls)

    def test_lists_do_not_mix_whole_and_decimal_numbers(self):
        """ROS refuses a list like [0, 0.5]."""
        for group in self.groups.values():
            for value in group.values():
                if isinstance(value, list):
                    self.assertEqual(len({type(item) for item in value}), 1, value)

    def test_wrong_rates_are_refused(self):
        for changes in ({'rate_hz': 0.0}, {'status_rate_hz': 0.0}, {'mode_timeout_s': -1.0},
                        {'rate_hz': 5.0, 'status_rate_hz': 10.0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                NodeParameters(**changes)

    def test_mounting_points_match_the_vehicle(self):
        """The YAML file repeats numbers of vehicle.yaml, which is the source."""
        path = find_vehicle_file()
        if path is None:
            self.skipTest('vehicle.yaml is not part of this workspace')
        vehicle = yaml.safe_load(path.read_text(encoding='utf-8'))
        for sensor in ('imu', 'pressure', 'dvl'):
            self.assertEqual(self.groups['state_estimation'][f'{sensor}_position'],
                             vehicle['sensors'][sensor]['position_m']['value'], sensor)
        self.assertEqual(self.groups['sensors']['water_density'],
                         vehicle['hydrostatics']['water_density_kg_m3']['value'])
        self.assertEqual(self.groups['sensors']['pressure_max'],
                         vehicle['sensors']['pressure']['range_pa']['value'])


class TestSkeletons(unittest.TestCase):
    """A function is either written or says clearly that it is missing."""

    def test_missing_functions_name_themselves(self):
        estimator = StateEstimator(StateEstimatorParameters())
        search = PipelineSearch(PipelineSearchParameters())
        following = PipelineFollowing(PipelineFollowingParameters())
        guidance = WaypointGuidance(WaypointParameters(), [])
        logic = MissionLogic(MissionParameters())
        for function, arguments in (
                (estimator.reset, 0), (estimator.add_imu, 1), (estimator.add_pressure, 1),
                (estimator.add_dvl, 1), (estimator.add_altitude, 1), (estimator.estimate, 1),
                (logic.decide, 1), (search.start, 2), (search.update, 3), (following.start, 2),
                (following.update, 3), (guidance.start, 2), (guidance.update, 3)):
            name = function.__qualname__
            if has_open_task(function):
                with self.assertRaisesRegex(NotImplementedError, re.escape(name)):
                    function(*[None] * arguments)


class TestProjectRules(unittest.TestCase):
    """Rules that a later change must not break."""

    def test_no_ground_truth(self):
        """The navigation must work with the sensors of the vehicle alone."""
        files = SOURCES + sorted((PACKAGE / 'config').iterdir())
        files += [PACKAGE / 'setup.py', PACKAGE / 'package.xml']
        for path in files:
            self.assertNotIn('ground_truth', path.read_text(encoding='utf-8'), path.name)

    def test_thrusters_belong_to_the_control_package(self):
        for path in SOURCES:
            self.assertNotIn('thrusters/setpoints', path.read_text(encoding='utf-8'), path.name)

    def test_only_the_node_needs_ros(self):
        """Everything else can be tested without ROS."""
        for path in SOURCES:
            if path.name in ('navigation_node.py', 'node_support.py'):
                continue
            self.assertNotRegex(path.read_text(encoding='utf-8'),
                                r'(?m)^\s*(import|from) (rclpy|\w+_msgs|\w+_interfaces)')

    def test_dependencies(self):
        """package.xml lists every imported package."""
        root = ElementTree.parse(PACKAGE / 'package.xml').getroot()
        listed = {element.text for element in root if element.tag.endswith('depend')}
        used = set()
        for path in SOURCES:
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                if isinstance(node, ast.Import):
                    used |= {alias.name.split('.')[0] for alias in node.names}
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    used.add(node.module.split('.')[0])
        used -= set(sys.stdlib_module_names) | {'auv_navigation', '__future__'}
        self.assertEqual({SYSTEM_PACKAGES.get(name, name) for name in used} - listed, set())

    def test_programs_exist(self):
        """Every program in setup.py has its module with a main function."""
        text = (PACKAGE / 'setup.py').read_text(encoding='utf-8')
        programs = re.findall(r"'(\w+) = auv_navigation\.(\w+):main'", text)
        self.assertEqual([name for name, _ in programs], ['navigation_node'])
        for _, module in programs:
            source = (PACKAGE / 'auv_navigation' / f'{module}.py').read_text(encoding='utf-8')
            self.assertIn('\ndef main(', source)


class TestSensorParameters(unittest.TestCase):
    """Default values in the code and in the YAML file tell the same story."""

    def test_timeouts_cover_several_periods(self):
        """One lost message must not make an input stale."""
        rates = {'imu': 100.0, 'pressure': 20.0, 'dvl': 10.0, 'altitude': 10.0}
        timeouts = SensorParameters().timeouts()
        for name, rate in rates.items():
            self.assertGreaterEqual(timeouts[name] * rate, 5.0, name)


if __name__ == '__main__':
    unittest.main()
