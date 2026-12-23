"""Checks of the whole package: settings, dependencies and references to other packages."""

import ast
from pathlib import Path
import re
import sys
import unittest
import xml.etree.ElementTree as ElementTree

import yaml

PACKAGE = Path(__file__).resolve().parents[1]
WORKSPACE = PACKAGE.parent
SOURCES = sorted([*(PACKAGE / 'auv_bringup').glob('*.py'), *(PACKAGE / 'launch').glob('*.py')])


def config(name, package='auv_bringup'):
    """Read a YAML file of a package in this workspace."""
    return yaml.safe_load((WORKSPACE / package / 'config' / name).read_text(encoding='utf-8'))


def parameters(name, package):
    """List the ROS parameters in a file of another package, whatever node name it uses."""
    names = set()
    for content in config(name, package).values():
        names |= flat(content['ros__parameters'])
    return names


def constant(path, name):
    """Return the names of the keys of a dictionary defined at the top of a source file."""
    for node in ast.parse(path.read_text(encoding='utf-8')).body:
        targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, 'target', None)]
        if any(isinstance(target, ast.Name) and target.id == name for target in targets):
            return [key.value for key in node.value.keys]
    raise KeyError(name)


def flat(values, prefix=''):
    """List the full names of nested parameters."""
    names = set()
    for key, value in values.items():
        names |= flat(value, f'{prefix}{key}.') if isinstance(value, dict) else {prefix + key}
    return names


class TestSettings(unittest.TestCase):
    """The YAML files."""

    def test_simulation(self):
        """Every launch argument has a default, and nothing else is in the file."""
        arguments = constant(PACKAGE / 'auv_bringup' / 'launch_support.py', 'ARGUMENTS')
        self.assertEqual({*config('simulation.yaml'), 'sensors'}, set(arguments))

    def test_survey(self):
        """The same for the survey."""
        self.assertEqual(set(config('mission.yaml')['survey']),
                         set(constant(PACKAGE / 'launch' / 'survey.launch.py', 'ARGUMENTS')))

    def test_mission_parameters_exist(self):
        """A misspelled parameter of navigation_node would be ignored without a message."""
        known = parameters('navigation.yaml', 'auv_navigation')
        self.assertEqual(set(config('mission.yaml')['autonomous']['navigation_node']) - known,
                         set())

    def test_recorder_parameters_exist(self):
        """The same for the conditions written by dataset_recorder."""
        known = parameters('perception.yaml', 'auv_perception')
        text = (PACKAGE / 'auv_bringup' / 'launch_support.py').read_text(encoding='utf-8')
        self.assertIn("f'recorder.{kind}'", text)
        self.assertLessEqual({f'recorder.{kind}' for kind in
                              ('scenario', 'deployment', 'water', 'lighting', 'current')}, known)

    def test_topics(self):
        """Every topic of the connection check is complete, ground truth included."""
        topics = config('sensors.yaml')['topics']
        for name, entry in topics.items():
            self.assertTrue(name.startswith('/auv/'))
            self.assertRegex(entry['type'], r'^\w+/msg/\w+$')
            self.assertGreater(entry['rate_hz'], 0)
            self.assertIsInstance(entry['required'], bool)
        self.assertTrue(topics['/auv/ground_truth/odometry']['required'])


class TestReferences(unittest.TestCase):
    """Names that belong to other packages."""

    def test_programs_exist(self):
        """Every program started by a launch file is installed by its package."""
        text = (PACKAGE / 'auv_bringup' / 'launch_support.py').read_text(encoding='utf-8')
        used = re.findall(r"package='(auv_\w+)', executable='(\w+)'", text)
        self.assertGreaterEqual(len(used), 5)
        for package, program in used:
            setup = (WORKSPACE / package / 'setup.py').read_text(encoding='utf-8')
            self.assertRegex(setup, rf"'{program} = {package}\.\w+:main'")

    def test_dependencies(self):
        """The file package.xml lists every imported package."""
        root = ElementTree.parse(PACKAGE / 'package.xml').getroot()
        listed = {element.text for element in root if element.tag.endswith('depend')}
        used = set()
        for path in SOURCES:
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                if isinstance(node, ast.Import):
                    used |= {alias.name.split('.')[0] for alias in node.names}
                elif isinstance(node, ast.ImportFrom):
                    used.add(node.module.split('.')[0])
        used -= set(sys.stdlib_module_names) | {'auv_bringup'}
        self.assertEqual({{'yaml': 'python3-yaml'}.get(name, name) for name in used} - listed,
                         set())


if __name__ == '__main__':
    unittest.main()
