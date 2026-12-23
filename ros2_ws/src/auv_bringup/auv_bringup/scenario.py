"""
Prepare simulator and dataset tools for the launch files (plain Python, no ROS).

The composer and all other simulation tools are in `<repository>/simulation/scripts`, outside of
the ROS workspace.  This module finds the repository, calls the composer and translates the result
into what the launch files need.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import math
import os
from pathlib import Path
import shlex
import sys
import tempfile
from types import ModuleType
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ElementTree

import yaml

ENV_ROOT = 'AUV_PROJECT_ROOT'
"""Environment variable with the folder of the repository, for unusual install places."""

PROFILES = ('water', 'lighting', 'current', 'deployment', 'sensors')
"""Kinds of profiles in simulation/environment/."""

HEADLESS_SENSORS = 'physics_only'
"""The simulator without graphics aborts as soon as a scenario has a camera, sonar or lamp."""

VISION = ('camera', 'segmentation', 'depth', 'fls', 'lamps')
"""Entries of a sensor profile that need graphics."""

QUALITIES = ('low', 'medium', 'high')


class ScenarioError(Exception):
    """The simulator cannot be started; the message says what to do."""


@dataclass(frozen=True)
class Frame:
    """Fixed transform from the body frame of the vehicle to one sensor."""

    parent: str
    child: str
    xyz: tuple[float, float, float]
    """Position in the parent frame [m]."""
    rpy: tuple[float, float, float]
    """Roll, pitch, yaw [rad], rotation Rz(yaw) * Ry(pitch) * Rx(roll)."""


@dataclass(frozen=True)
class Scene:
    """A composed scenario and everything that belongs to it."""

    name: str
    file: Path
    """Scenario for the simulator (.scn)."""
    data: Path
    """Data directory of the simulator, `<repository>/simulation`."""
    profiles: dict[str, str]
    """Kind of profile -> name."""
    frames: tuple[Frame, ...]
    """Mounts of the sensors that exist in this scenario."""
    current_file: Path
    """Profile of the water current after all overrides (YAML)."""
    still_water: bool
    """True when this profile never moves the water."""
    pipeline_heading_deg: float
    """Direction of the pipeline at its start, clockwise from north."""
    vehicle_position: tuple[float, float, float]
    """Start position of the vehicle, world NED [m]."""


def project_root(start: Path | None = None) -> Path:
    """
    Find the folder of the repository.

    :param start: file or folder to start from, default: this module.  All parent folders are
        tried, so it works from the source tree and from ros2_ws/install.
    :return: absolute path; the environment variable AUV_PROJECT_ROOT comes first.
    """
    value = os.environ.get(ENV_ROOT)
    if value:
        root = Path(value).expanduser().resolve()
        if not _is_root(root):
            raise ScenarioError(f'{ENV_ROOT}={value} is not the folder of this repository')
        return root
    here = Path(start or __file__).resolve()
    for folder in (here, *here.parents):
        if _is_root(folder):
            return folder
    raise ScenarioError(f'cannot find the folder simulation/scripts above {here}: set {ENV_ROOT} '
                        'to the folder of the repository')


def _is_root(folder: Path) -> bool:
    """Tell whether this folder is the repository."""
    return (folder / 'simulation' / 'scripts' / 'compose_scenario.py').is_file()


def simulation_module(name: str) -> ModuleType:
    """
    Import a module of the simulation tools.

    :param name: for example `compose_scenario` or `auvsim.environment`.
    """
    folder = str(project_root() / 'simulation' / 'scripts')
    if folder not in sys.path:
        sys.path.append(folder)
    return importlib.import_module(name)


def compose_scene(scenario: str, profiles: Mapping[str, str], headless: bool = False,
                  overrides: Sequence[str] = (), folder: Path | None = None) -> Scene:
    """
    Compose a scenario into a temporary folder.

    :param scenario: `development` or `pipeline_1000m`.
    :param profiles: kind -> name; an empty name means the default of the scenario.
    :param headless: True for the simulator without graphics.
    :param overrides: changes of single values, `group.key=value`.
    :param folder: folder for the files, default: a new temporary folder.
    :return: description of the scene.
    """
    chosen = {kind: profiles.get(kind) or None for kind in PROFILES}
    if headless:
        if chosen['sensors'] not in (None, HEADLESS_SENSORS):
            raise ScenarioError(f'headless:=true works only with sensors:={HEADLESS_SENSORS}, not '
                                f'with {chosen["sensors"]}: cameras and lamps need graphics')
        chosen['sensors'] = HEADLESS_SENSORS
    root = project_root()
    composer = simulation_module('compose_scenario')
    environment = simulation_module('auvsim.environment')
    folder = folder or Path(tempfile.mkdtemp(prefix='auv_scene_'))
    path = folder / f'{scenario}.scn'
    try:
        result = composer.compose(scenario, **chosen, overrides=list(overrides), out=path)
    except composer.MissingAssets as error:
        command = error.command.replace('python ', 'python3 ', 1)
        raise ScenarioError('the generated files of this scenario are missing.  Create them once '
                            f'with:\n  cd {shlex.quote(str(root))} && {command}') from error
    except (composer.ComposeError, environment.ProfileError) as error:
        raise ScenarioError(str(error)) from error
    current = folder / 'current.yaml'
    current.write_text(yaml.safe_dump(result.profiles['current'], sort_keys=False),
                       encoding='utf-8', newline='\n')
    x, y, z = (float(value) for value in result.robot_pose['position'])
    return Scene(
        name=scenario, file=path, data=root / 'simulation', profiles=dict(result.names),
        frames=tuple(sensor_frames(path)), current_file=current,
        still_water=environment.CurrentModel(result.profiles['current']).max_speed() == 0.0,
        pipeline_heading_deg=math.degrees(result.pipeline.heading), vehicle_position=(x, y, z))


def sensor_frames(scenario: Path) -> list[Frame]:
    """
    Read the sensor mounts from a composed scenario.

    The composer copies them from vehicle.yaml.  Reading them here guarantees that the transforms
    describe exactly the sensors the simulator has loaded.

    :param scenario: composed scenario file.
    :return: one frame per sensor, named like the frame ids of the simulator (`auv/imu`); the
        ground truth has none.  The altimeter frame has its x axis along the beam, as in RViz.
    """
    frames = []
    for robot in ElementTree.parse(scenario).getroot().iter('robot'):
        name, link = robot.get('name'), robot.find('base_link').get('name')
        for sensor in robot.findall('sensor'):
            if sensor.get('type') == 'odometry':
                continue
            origin = sensor.find('origin')
            frame = Frame(f'{name}/{link}', f'{name}/{sensor.get("name")}',
                          _numbers(origin.get('xyz')), _numbers(origin.get('rpy')))
            frames.append(frame)
            if sensor.get('type') == 'dvl':
                frames.append(Frame(frame.parent, frame.child + '_altitude', frame.xyz,
                                    (0.0, -math.pi / 2.0, 0.0)))
    return frames


def _numbers(text: str) -> tuple[float, float, float]:
    """Read three numbers from an XML attribute."""
    x, y, z = (float(value) for value in text.split())
    return x, y, z


def split_overrides(text: str) -> list[str]:
    """Cut `a.b=1; c.d=[0, 1]` into single assignments."""
    return [part.strip() for part in text.split(';') if part.strip()]


def sensor_overrides(values: Mapping[str, Any] | None, headless: bool = False) -> list[str]:
    """
    Turn {'camera.rate_hz': 5} into ['sensors.camera.rate_hz=5'] for the composer.

    :param values: `overrides` of config/sensors.yaml.
    :param headless: True leaves out everything that needs graphics.
    """
    return [f'sensors.{key}={yaml.safe_dump(value, default_flow_style=True).splitlines()[0]}'
            for key, value in (values or {}).items()
            if not (headless and key.split('.')[0] in VISION)]


def simulator_command(scene: Scene, headless: bool, rate: float, width: int, height: int,
                      quality: str) -> tuple[str, list[str]]:
    """
    Return the simulator program and its arguments.

    :param scene: composed scenario.
    :param headless: True for the program without graphics.
    :param rate: physics steps per second.
    :param width: width of the window [px].
    :param height: height of the window [px].
    :param quality: low, medium or high.
    """
    if not rate > 0.0:
        raise ScenarioError('rate must be positive')
    arguments = [str(scene.data), str(scene.file), f'{rate:g}']
    if headless:
        return 'stonefish_simulator_nogpu', arguments
    if quality not in QUALITIES:
        raise ScenarioError(f'quality "{quality}" does not exist, use {", ".join(QUALITIES)}.  '
                            'The simulator would silently take any other word for medium; for a '
                            'small graphics card use quality:=low')
    if width < 160 or height < 120:
        raise ScenarioError('the window must have at least 160 x 120 pixels')
    return 'stonefish_simulator', [*arguments, str(width), str(height), quality]


def texture_defaults(environment: Mapping[str, str]) -> dict[str, str]:
    """
    Return the launch arguments given by variables that are already set.

    :param environment: environment variables, for example `STONEFISH_TEX_COMPRESS=0`.
    :return: launch argument -> text.
    """
    values = {}
    for name in ('tex_compress', 'tex_max', 'tex_lazy', 'tex_dedup'):
        value = environment.get('STONEFISH_' + name.upper())
        if value and name in ('tex_lazy', 'tex_dedup'):
            value = 'false' if value == '0' else 'true'
        if value:
            values[name] = value
    return values


def texture_environment(compress: int, limit: int, lazy: bool, dedup: bool) -> dict[str, str]:
    """
    Return the environment variables that save video memory, for the preview only.

    :param compress: 0 = no compression, 1 = colour textures, 2 = normal maps as well.
    :param limit: longest side of a texture [px], 0 = no limit.
    :param lazy: load only the textures that are used.
    :param dedup: load a file that is used several times only once.
    """
    if compress not in (0, 1, 2) or limit < 0:
        raise ScenarioError('tex_compress must be 0, 1 or 2 and tex_max must not be negative')
    return {
        'STONEFISH_TEX_COMPRESS': str(compress),
        'STONEFISH_TEX_MAX': str(limit),
        'STONEFISH_TEX_LAZY': str(int(lazy)),
        'STONEFISH_TEX_DEDUP': str(int(dedup)),
    }


def graphics_environment(root: Path, prime: str = 'auto') -> dict[str, str]:
    """
    Return the environment variables every program that uses Stonefish needs.

    :param root: folder of the repository.
    :param prime: `true` = use the NVIDIA card of a laptop with two graphics chips, `false` = do
        not, `auto` = when the NVIDIA driver is loaded.
    """
    if prime not in ('auto', 'true', 'false'):
        raise ScenarioError('prime must be auto, true or false')
    # The window is made for X11; on a Wayland desktop it runs through Xwayland.
    values = {'SDL_VIDEODRIVER': os.environ.get('SDL_VIDEODRIVER', 'x11')}
    library = root / 'simulation' / 'stonefish' / 'install' / 'lib'
    if library.is_dir():
        paths = [str(library), *filter(None, [os.environ.get('LD_LIBRARY_PATH')])]
        values['LD_LIBRARY_PATH'] = ':'.join(paths)
    if prime == 'true' or (prime == 'auto' and Path('/proc/driver/nvidia/version').exists()):
        values['__NV_PRIME_RENDER_OFFLOAD'] = '1'
        values['__GLX_VENDOR_LIBRARY_NAME'] = 'nvidia'
    return values


def survey_command(root: Path, settings: Mapping[str, str]) -> list[str]:
    """
    Return the command line of the paired image capture.

    :param root: folder of the repository.
    :param settings: texts of the launch arguments: `plan`, `pose_log`, `waypoints` (at most one
        of them), `scenario`, `samples`, `seed`, `dataset_dir`, `limit`, `dry_run`, `options`.
    """
    script = root / 'simulation' / 'scripts' / 'capture_pairs.py'
    if not script.is_file():
        raise ScenarioError(f'{script} does not exist')
    sources = [name for name in ('plan', 'pose_log', 'waypoints') if settings.get(name)]
    if len(sources) > 1:
        raise ScenarioError(f'give only one of {", ".join(sources)}')
    for name in sources:
        if not Path(settings[name]).expanduser().is_file():
            raise ScenarioError(f'{name}: {settings[name]} does not exist')
    command = [sys.executable, str(script)]
    if settings.get('plan'):  # a plan already contains the scenario, the seed and the poses
        command += ['--plan', str(Path(settings['plan']).expanduser())]
    else:
        command += ['--scenario', settings['scenario'], '--samples', settings['samples'],
                    '--seed', settings['seed']]
    for name in ('pose_log', 'waypoints'):
        if settings.get(name):
            command += ['--' + name.replace('_', '-'), str(Path(settings[name]).expanduser())]
    if settings.get('dataset_dir'):
        command += ['--dataset-dir', str(Path(settings['dataset_dir']).expanduser())]
    if settings.get('limit'):
        command += ['--limit', settings['limit']]
    if settings.get('dry_run') == 'true':
        command.append('--dry-run')
    return command + shlex.split(settings.get('options', ''))
