"""Tests of the preparation of simulator and survey."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from auv_bringup import scenario
import small_repository

PACKAGE = Path(__file__).resolve().parents[1]

COMPOSE = """
import json, sys
from pathlib import Path
from auv_bringup import scenario
results = {}
for name, options in json.loads(sys.argv[1]).items():
    folder = Path(sys.argv[2]) / name
    folder.mkdir()
    try:
        scene = scenario.compose_scene(folder=folder, **options)
    except scenario.ScenarioError as error:
        results[name] = {'error': str(error)}
        continue
    results[name] = {
        'data': str(scene.data), 'profiles': scene.profiles,
        'text': scene.file.read_text(encoding='utf-8'),
        'current': scene.current_file.read_text(encoding='utf-8'),
        'heading': scene.pipeline_heading_deg, 'position': scene.vehicle_position,
        'still': scene.still_water,
        'frames': [[f.parent, f.child, f.xyz, f.rpy] for f in scene.frames]}
print(json.dumps(results))
"""
CASES = {
    'default': {},
    'headless': {'headless': True, 'profiles': {'deployment': 'offset_mid_water'}},
    'changed': {'profiles': {'current': 'time_varying', 'water': 'turbid'},
                'overrides': ['current.velocity_m_s=[0.05, 0.0, 0.0]',
                              'sensors.fls={enabled: true, rate_hz: 5}']},
    'no assets': {'scenario': 'pipeline_1000m'},
    'no water': {'profiles': {'water': 'soup'}},
    'no scenario': {'scenario': 'moon'},
    'camera without graphics': {'headless': True, 'profiles': {'sensors': 'full'}},
}


class TestProjectRoot(unittest.TestCase):
    """Search for the repository."""

    def setUp(self):
        """Create an almost empty repository."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        scripts = self.root / 'simulation' / 'scripts'
        scripts.mkdir(parents=True)
        (scripts / 'compose_scenario.py').write_text('', encoding='utf-8')
        environment = mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop(scenario.ENV_ROOT, None)

    def test_walks_up(self):
        """It is found from the installed package and from the source tree."""
        for place in ('ros2_ws/install/auv_bringup/lib/python3.14/site-packages/auv_bringup',
                      'ros2_ws/src/auv_bringup/auv_bringup'):
            folder = self.root / place
            folder.mkdir(parents=True)
            self.assertEqual(scenario.project_root(folder / 'scenario.py'), self.root)

    def test_environment_variable(self):
        """The variable wins; a wrong value is an error and not silently ignored."""
        os.environ[scenario.ENV_ROOT] = str(self.root)
        self.assertEqual(scenario.project_root(Path(tempfile.gettempdir())), self.root)
        os.environ[scenario.ENV_ROOT] = str(self.root / 'simulation')
        with self.assertRaises(scenario.ScenarioError):
            scenario.project_root()

    def test_not_found(self):
        """Without a repository the message names the variable."""
        with self.assertRaisesRegex(scenario.ScenarioError, scenario.ENV_ROOT):
            scenario.project_root(self.root.parent / 'nowhere' / 'scenario.py')


class TestCommandLine(unittest.TestCase):
    """Arguments of the simulator."""

    def setUp(self):
        """Describe a scene."""
        self.scene = scenario.Scene(
            name='development', file=Path('/tmp/a.scn'), data=Path('/repo/simulation'),
            profiles={}, frames=(), current_file=Path('/tmp/current.yaml'), still_water=True,
            pipeline_heading_deg=0.0, vehicle_position=(0.0, 0.0, 1.5))

    def test_with_graphics(self):
        """Six values in the order of the program."""
        program, arguments = scenario.simulator_command(
            self.scene, False, 100.0, 960, 540, 'low')
        self.assertEqual(program, 'stonefish_simulator')
        self.assertEqual(arguments, [str(Path('/repo/simulation')), str(Path('/tmp/a.scn')), '100',
                                     '960', '540', 'low'])

    def test_without_graphics(self):
        """Three values, the window does not matter."""
        program, arguments = scenario.simulator_command(self.scene, True, 200.0, 0, 0, 'low')
        self.assertEqual(program, 'stonefish_simulator_nogpu')
        self.assertEqual(len(arguments), 3)

    def test_quality_minimal_is_refused(self):
        """The ROS simulator would silently use medium for it."""
        with self.assertRaisesRegex(scenario.ScenarioError, 'medium'):
            scenario.simulator_command(self.scene, False, 100.0, 960, 540, 'minimal')

    def test_impossible_values(self):
        """A rate of zero and a tiny window are refused."""
        for rate, width in ((0.0, 960), (-1.0, 960), (100.0, 10)):
            with self.assertRaises(scenario.ScenarioError):
                scenario.simulator_command(self.scene, False, rate, width, 540, 'low')


class TestEnvironment(unittest.TestCase):
    """Environment variables of the simulator."""

    def test_textures(self):
        """All four switches are always set."""
        self.assertEqual(scenario.texture_environment(1, 1024, True, False), {
            'STONEFISH_TEX_COMPRESS': '1', 'STONEFISH_TEX_MAX': '1024',
            'STONEFISH_TEX_LAZY': '1', 'STONEFISH_TEX_DEDUP': '0'})
        for compress, limit in ((3, 0), (1, -1)):
            with self.assertRaises(scenario.ScenarioError):
                scenario.texture_environment(compress, limit, True, True)

    def test_variables_that_are_already_set(self):
        """They become launch arguments, all others keep their default."""
        self.assertEqual(scenario.texture_defaults({}), {})
        self.assertEqual(
            scenario.texture_defaults({'STONEFISH_TEX_COMPRESS': '0', 'STONEFISH_TEX_LAZY': '1',
                                       'STONEFISH_TEX_DEDUP': '0', 'STONEFISH_TEX_MAX': ''}),
            {'tex_compress': '0', 'tex_lazy': 'true', 'tex_dedup': 'false'})

    def test_library_and_graphics_card(self):
        """The local library comes first; the NVIDIA switch follows the argument."""
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, {'LD_LIBRARY_PATH': '/other'}):
            root = Path(folder)
            self.assertNotIn('LD_LIBRARY_PATH', scenario.graphics_environment(root, 'false'))
            library = root / 'simulation' / 'stonefish' / 'install' / 'lib'
            library.mkdir(parents=True)
            values = scenario.graphics_environment(root, 'true')
            self.assertEqual(values['LD_LIBRARY_PATH'], f'{library}:/other')
            self.assertEqual(values['__GLX_VENDOR_LIBRARY_NAME'], 'nvidia')
            self.assertNotIn('__GLX_VENDOR_LIBRARY_NAME',
                             scenario.graphics_environment(root, 'false'))
            with self.assertRaises(scenario.ScenarioError):
                scenario.graphics_environment(root, 'maybe')


class TestOverrides(unittest.TestCase):
    """Changes of single values."""

    def test_command_line(self):
        """A semicolon separates the assignments, lists may contain commas and blanks."""
        self.assertEqual(scenario.split_overrides(' a.b=1; c.d=[0.1, 0.2] ;'),
                         ['a.b=1', 'c.d=[0.1, 0.2]'])
        self.assertEqual(scenario.split_overrides(''), [])

    def test_sensor_settings(self):
        """Values are written as YAML; without graphics the cameras are left out."""
        values = {'camera.rate_hz': 15, 'imu.rate_hz': 50, 'fls.enabled': False}
        self.assertEqual(scenario.sensor_overrides(values),
                         ['sensors.camera.rate_hz=15', 'sensors.imu.rate_hz=50',
                          'sensors.fls.enabled=false'])
        self.assertEqual(scenario.sensor_overrides(values, headless=True),
                         ['sensors.imu.rate_hz=50'])
        self.assertEqual(scenario.sensor_overrides({'fls': {'enabled': True, 'rate_hz': 5}}),
                         ['sensors.fls={enabled: true, rate_hz: 5}'])
        self.assertEqual(scenario.sensor_overrides(None), [])


@unittest.skipUnless(small_repository.available(), 'the folder simulation is missing')
class TestCompose(unittest.TestCase):
    """The real composer with a box instead of the pipeline."""

    @classmethod
    def setUpClass(cls):
        """Compose all cases in one other process, because it imports the tools from the copy."""
        with tempfile.TemporaryDirectory() as folder:
            root = small_repository.build(Path(folder) / 'repository')
            out = Path(folder) / 'out'
            out.mkdir()
            cases = {name: {'scenario': 'development', 'profiles': {}, **options}
                     for name, options in CASES.items()}
            result = subprocess.run(
                [sys.executable, '-c', COMPOSE, json.dumps(cases), str(out)], cwd=PACKAGE,
                env={**os.environ, scenario.ENV_ROOT: str(root), 'PYTHONUTF8': '1'},
                capture_output=True, encoding='utf-8', check=False)
        if result.returncode:
            raise AssertionError(result.stderr)
        cls.scenes = json.loads(result.stdout)

    def test_default_scene(self):
        """Default profiles, camera and lamps, transforms of the vehicle."""
        scene = self.scenes['default']
        self.assertEqual(scene['profiles']['sensors'], 'development_preview')
        self.assertIn('/auv/thrusters/setpoints', scene['text'])
        self.assertIn('<light', scene['text'])
        self.assertTrue(scene['data'].endswith('simulation'))
        self.assertAlmostEqual(scene['heading'], 30.0)
        self.assertAlmostEqual(scene['position'][2], 1.5)
        self.assertTrue(scene['still'])
        frames = {child: (parent, xyz, rpy) for parent, child, xyz, rpy in scene['frames']}
        self.assertEqual(set(frames), {'auv/imu', 'auv/pressure', 'auv/dvl', 'auv/dvl_altitude',
                                       'auv/camera'})
        parent, xyz, rpy = frames['auv/camera']
        self.assertEqual(parent, 'auv/base_link')
        self.assertEqual(xyz, [0.3, 0.0, 0.0])
        for value, expected in zip(rpy, (math.radians(90 - 35), 0.0, math.pi / 2)):
            self.assertAlmostEqual(value, expected, places=6)

    def test_headless_scene(self):
        """No camera, sonar or lamp: the program without graphics would abort."""
        scene = self.scenes['headless']
        self.assertEqual(scene['profiles']['sensors'], 'physics_only')
        self.assertEqual(scene['profiles']['deployment'], 'offset_mid_water')
        for word in ('<light', 'type="camera"', 'type="fls"'):
            self.assertNotIn(word, scene['text'])

    def test_profiles_and_overrides(self):
        """Chosen profiles reach the scenario and the file of the environment node."""
        scene = self.scenes['changed']
        self.assertEqual(scene['profiles']['water'], 'turbid')
        self.assertFalse(scene['still'])
        self.assertIn('sum_of_sines', scene['current'])
        self.assertIn('0.05', scene['current'])
        self.assertIn('type="fls"', scene['text'])
        self.assertIn('auv/fls', [frame[1] for frame in scene['frames']])

    def test_errors_say_what_to_do(self):
        """Missing assets give the exact command, wrong names the known ones."""
        for case, text in (
                ('no assets', r'cd .* && python3 simulation/scripts/generate_pipeline\.py '
                              r'--preset pipeline_1000m'),
                ('no water', 'coastal_mild'), ('no scenario', 'development'),
                ('camera without graphics', 'physics_only')):
            self.assertRegex(self.scenes[case]['error'], text)


class TestSurvey(unittest.TestCase):
    """Command line of the paired image capture."""

    def setUp(self):
        """Create the script and an input file."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        scripts = self.root / 'simulation' / 'scripts'
        scripts.mkdir(parents=True)
        (scripts / 'capture_pairs.py').write_text('', encoding='utf-8')
        self.file = self.root / 'input.csv'
        self.file.write_text('', encoding='utf-8')
        self.settings = {'scenario': 'development', 'samples': '12', 'seed': '1'}

    def command(self, **changes):
        """Return the options behind the script."""
        return scenario.survey_command(self.root, {**self.settings, **changes})[2:]

    def test_automatic_survey(self):
        """Scenario, number and seed; empty settings add nothing."""
        self.assertEqual(self.command(plan='', dataset_dir='', limit='', dry_run='false'),
                         ['--scenario', 'development', '--samples', '12', '--seed', '1'])
        self.assertEqual(self.command(limit='3', dry_run='true', dataset_dir='/data',
                                      options='--quality medium')[6:],
                         ['--dataset-dir', str(Path('/data')), '--limit', '3', '--dry-run',
                          '--quality', 'medium'])

    def test_sources(self):
        """A plan replaces the settings of the survey, a pose log does not."""
        self.assertEqual(self.command(plan=str(self.file)), ['--plan', str(self.file)])
        self.assertIn('--pose-log', self.command(pose_log=str(self.file)))
        self.assertIn('--scenario', self.command(waypoints=str(self.file)))

    def test_errors(self):
        """Two sources, a missing file and a missing tool are refused."""
        for changes in ({'plan': str(self.file), 'pose_log': str(self.file)},
                        {'plan': str(self.root / 'missing.json')}):
            with self.assertRaises(scenario.ScenarioError):
                self.command(**changes)
        with self.assertRaises(scenario.ScenarioError):
            scenario.survey_command(self.root / 'simulation', self.settings)


if __name__ == '__main__':
    unittest.main()
