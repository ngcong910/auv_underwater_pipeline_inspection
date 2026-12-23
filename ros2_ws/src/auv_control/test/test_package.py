"""Checks of the whole package: settings, dependencies and the rules of the project."""

import ast
import math
from pathlib import Path
import re
import sys
import unittest
import xml.etree.ElementTree as ElementTree

from auv_control.attitude_controller import AttitudeController, AttitudeParameters
from auv_control.control_loop import ControlLoop, ControlSettings
from auv_control.controller_parameters import convert, flatten, number, numbers, rebuild
from auv_control.depth_controller import DepthController, DepthParameters
from auv_control.safety import MODE_MANUAL
from auv_control.teleop_logic import TeleopSettings
from auv_control.thruster_allocation import ThrusterAllocation
from auv_control.vehicle_state import StateTracker
from auv_control.velocity_controller import VelocityController, VelocityParameters
import yaml

PACKAGE = Path(__file__).resolve().parents[1]
SOURCES = sorted((PACKAGE / 'auv_control').glob('*.py'))
CONTROLLERS = {
    'attitude_controller': (AttitudeController, AttitudeParameters),
    'depth_controller': (DepthController, DepthParameters),
    'velocity_controller': (VelocityController, VelocityParameters),
}


def settings(node):
    """Return the parameters of one node in controllers.yaml with their full ROS names."""
    text = (PACKAGE / 'config' / 'controllers.yaml').read_text(encoding='utf-8')
    result = {}

    def collect(prefix, values):
        """Add a group with all its sub-groups."""
        for name, value in values.items():
            if isinstance(value, dict):
                collect(f'{prefix}{name}.', value)
            else:
                result[prefix + name] = value
    collect('', yaml.safe_load(text)[node]['ros__parameters'])
    return result


def declared(module):
    """Return the parameter names declared with a plain text in the source of a node."""
    tree = ast.parse((PACKAGE / 'auv_control' / module).read_text(encoding='utf-8'))
    names = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, 'attr', getattr(node.func, 'id', ''))
        if name in ('_number', '_numbers', '_age', '_text') \
                and isinstance(node.args[0], ast.Constant):
            names.add(node.args[0].value)
        elif name == 'declare' and isinstance(node.args[1], ast.Constant):
            names.add(node.args[1].value)
    return names


class TestSettingsFile(unittest.TestCase):
    """The names and values in config/controllers.yaml."""

    def test_names_of_control_node(self):
        """A misspelled name would be ignored by ROS without a message."""
        expected = declared('control_node.py')
        for name, (_, parameters) in CONTROLLERS.items():
            expected |= {f'{name}.enabled', *flatten(parameters(), name)}
        self.assertEqual(set(settings('control_node')), expected)

    def test_names_of_keyboard_teleop(self):
        """The same for the teleoperation node."""
        self.assertEqual(set(settings('keyboard_teleop')), declared('keyboard_teleop.py'))

    def test_controllers_are_off(self):
        """Nothing written by the student is active by default."""
        for name in CONTROLLERS:
            self.assertIs(settings('control_node')[f'{name}.enabled'], False)

    def test_values_have_the_right_type(self):
        """ROS refuses lists that mix 1 and 1.0; the values must build valid settings."""
        values = settings('control_node')
        for name in ('open_loop_gain', 'max_velocity', 'max_wrench'):
            self.assertTrue(all(isinstance(value, float) for value in values[name]))
        ControlSettings(values['open_loop_gain'], values['max_velocity'], values['max_wrench'],
                        values['max_force_rate'], values['command_timeout_s'],
                        values['mode_timeout_s'], 1.0 / values['control_rate_hz'])
        keyboard = settings('keyboard_teleop')
        self.assertTrue(all(isinstance(value, float) for value in keyboard['speed_levels']))
        TeleopSettings(tuple(keyboard['speed_levels']), keyboard['start_level'],
                       keyboard['yaw_rate_per_speed'], keyboard['key_timeout_s'],
                       tuple(keyboard['observer_views']))

    def test_limits_fit_the_vehicle(self):
        """The wrench limits do not exceed what the thrusters can do on one axis."""
        allocation = ThrusterAllocation.from_file(PACKAGE / 'config' / 'thrusters.yaml')
        for axis, limit in enumerate(settings('control_node')['max_wrench']):
            self.assertLessEqual(limit, 1.02 * allocation.max_wrench(axis))

    def test_same_water_as_the_vehicle(self):
        """Depth is computed with the density the simulator uses."""
        data = yaml.safe_load((PACKAGE / 'config' / 'thrusters.yaml').read_text(encoding='utf-8'))
        self.assertEqual(settings('control_node')['water_density'], data['water_density_kg_m3'])


class TestParameterTranslation(unittest.TestCase):
    """Dataclass <-> ROS parameter names."""

    def test_round_trip(self):
        """All fields are listed and come back."""
        values = flatten(AttitudeParameters(), 'attitude_controller')
        self.assertIn('attitude_controller.roll.kp', values)
        values['attitude_controller.roll.kp'] = 3  # an integer in the YAML file
        result = rebuild(AttitudeParameters(), 'attitude_controller', values)
        self.assertEqual(result.roll.kp, 3.0)
        self.assertIsInstance(result.roll.kp, float)
        self.assertEqual(result.pitch, AttitudeParameters().pitch)

    def test_wrong_types(self):
        """Text, a truth value or NaN instead of a number is refused."""
        for value, default in (('1.0', 0.0), (True, 0.0), (1, False), (1.5, 2), (math.nan, 0.0),
                               (1.0, (0.0,)), ('12', (0.0,)), ([1.0, 'x'], (0.0,))):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'name'):
                convert('name', value, default)

    def test_accepted_values(self):
        """An integer is a number too, and infinity may mean that there is no limit."""
        self.assertEqual(convert('name', math.inf, 0.0), math.inf)
        self.assertEqual(convert('name', [1, 2.5], (0.0, 0.0)), (1.0, 2.5))
        self.assertEqual(convert('name', 'text', ''), 'text')


class TestNumbers(unittest.TestCase):
    """Checks of the parameters of the nodes."""

    def test_number(self):
        """The limits belong to the range; everything else is refused with the name."""
        self.assertEqual(number('rate', 5, 5.0, 500.0), 5.0)
        self.assertIsInstance(number('rate', 5, 5.0, 500.0), float)
        for value in (4.9, 501, math.nan, math.inf, -math.inf, '5', True, None, [5.0]):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'rate'):
                number('rate', value, 5.0, 500.0)

    def test_numbers(self):
        """A list needs the right length and finite numbers."""
        self.assertEqual(numbers('gain', [1, 2.0], 2), [1.0, 2.0])
        for value in ([1.0], [1.0, 2.0, 3.0], 5.0, 'ab', [1.0, math.nan], [1.0, 'x']):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'gain'):
                numbers('gain', value, 2)


class TestDeliveredControllers(unittest.TestCase):
    """The controllers as they are in the repository."""

    def test_switched_on_without_gains(self):
        """Neither a skeleton nor a controller with zero gains disturbs the open-loop part."""
        loop = ControlLoop(
            ThrusterAllocation.from_file(PACKAGE / 'config' / 'thrusters.yaml'),
            ControlSettings([20.0] * 6, [1.0] * 6, [30.0] * 6, 1e6),
            StateTracker('sensors', {'imu': 1.0, 'pressure': 1.0, 'dvl': 1.0, 'altitude': 1.0,
                                     'navigation': 1.0}),
            {name: controller(parameters())
             for name, (controller, parameters) in CONTROLLERS.items()})
        loop.tracker.set_imu((0.0,) * 3, (0.0,) * 3, 0.0)
        loop.tracker.set_depth(5.0, 0.0)
        loop.tracker.set_dvl((0.0,) * 3, True, 0.0)
        loop.set_mode(MODE_MANUAL, 0.0)
        loop.set_command(MODE_MANUAL, [0.5, 0, 0, 0, 0, 0], 0.0)
        self.assertAlmostEqual(loop.step(0.0).wrench[0], 10.0)
        self.assertFalse(loop.estop.active)


class TestProjectRules(unittest.TestCase):
    """Rules that a later change must not break."""

    def test_no_ground_truth_in_control(self):
        """Only the evaluation tool may read the true motion of the simulator."""
        for path in SOURCES:
            if path.name != 'thruster_test.py':
                self.assertNotIn('/auv/ground_truth', path.read_text(encoding='utf-8'), path.name)

    def test_one_owner_of_the_thrusters(self):
        """Only control_node and the pulse test name the setpoint topic."""
        users = [path.name for path in SOURCES
                 if "'/auv/thrusters/setpoints'" in path.read_text(encoding='utf-8')]
        self.assertEqual(users, ['control_node.py', 'thruster_test.py'])

    def test_dependencies(self):
        """The file package.xml lists every imported package."""
        root = ElementTree.parse(PACKAGE / 'package.xml').getroot()
        listed = {element.text for element in root if element.tag.endswith('depend')}
        system = {'numpy': 'python3-numpy', 'yaml': 'python3-yaml'}
        used = set()
        for path in SOURCES:
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    names = [node.module]
                used |= {name.split('.')[0] for name in names}
        used -= set(sys.stdlib_module_names) | {'auv_control', '__future__'}
        self.assertEqual({system.get(name, name) for name in used} - listed, set())

    def test_programs_exist(self):
        """Every program in setup.py has its module with a main function."""
        text = (PACKAGE / 'setup.py').read_text(encoding='utf-8')
        programs = re.findall(r"'(\w+) = auv_control\.(\w+):main'", text)
        self.assertEqual([name for name, _ in programs],
                         ['control_node', 'keyboard_teleop', 'thruster_test'])
        for _, module in programs:
            source = (PACKAGE / 'auv_control' / f'{module}.py').read_text(encoding='utf-8')
            self.assertIn('\ndef main(', source)


if __name__ == '__main__':
    unittest.main()
