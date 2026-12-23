"""
Build a small copy of the repository for the tests.

It contains the real composer, the real profiles and the real vehicle, but only a box instead of
the generated pipeline, so the tests need neither the pipeline files nor the simulator.
"""

import json
from pathlib import Path
import shutil

SOURCE = Path(__file__).resolve().parents[4]
"""Folder of the real repository."""

FRAGMENT = """<fragment>
  <looks><look name="test_pipe" gray="0.5" roughness="0.8"/></looks>
  <static name="pipe_section_0000" type="cylinder">
    <dimensions radius="0.25" height="30"/>
    <origin xyz="0 0 0" rpy="0 1.5707963 0"/>
    <material name="Steel"/>
    <look name="test_pipe"/>
    <world_transform xyz="15 0 11.8" rpy="0 0 0"/>
  </static>
</fragment>
"""

CATALOG = {'name': 'development', 'seed': 1, 'generator_version': 'test', 'water_depth_m': 12.0,
           'start_frame': {'x': 0.0, 'y': 0.0, 'z': 11.8, 'heading_deg': 30.0}}


def available() -> bool:
    """Tell whether the simulation part of the repository exists next to this workspace."""
    simulation = SOURCE / 'simulation'
    return ((simulation / 'scripts' / 'compose_scenario.py').is_file()
            and (simulation / 'vehicles' / 'auv_white' / 'meshes' / 'hull_physics.obj').is_file()
            and (simulation / 'environment' / 'currents' / 'calm.yaml').is_file())


def build(folder: Path) -> Path:
    """
    Copy what the composer needs; only the pipeline `development` exists.

    :param folder: folder for the copy, must not exist yet.
    :return: folder of the copy.
    """
    skipped = shutil.ignore_patterns('__pycache__', 'build*', 'sim_tool', 'tests')
    for name in ('scripts', 'environment', 'vehicles/auv_white'):
        shutil.copytree(SOURCE / 'simulation' / name, folder / 'simulation' / name, ignore=skipped)
    (folder / 'simulation' / 'scenarios').mkdir()
    shutil.copy(SOURCE / 'simulation' / 'scenarios' / 'scenarios.yaml',
                folder / 'simulation' / 'scenarios')
    target = folder / 'simulation' / 'assets' / 'pipelines' / 'development'
    target.mkdir(parents=True)
    (target / 'fragment.xml').write_text(FRAGMENT, encoding='utf-8')
    (target / 'catalog.json').write_text(json.dumps(CATALOG), encoding='utf-8')
    return folder
