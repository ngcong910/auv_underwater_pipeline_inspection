"""Locations inside the repository.

`simulation/` is the data directory of the simulator: every file name inside a .scn file is
relative to it.  The repository root is found from the environment variable AUV_PROJECT_ROOT or
from the position of this file, so the tools work from any working directory.
"""

import os
from pathlib import Path

import yaml

ENV_ROOT = "AUV_PROJECT_ROOT"
YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)     # the C version is 10 x faster


def repo_root():
    """Repository root folder (the one that contains `simulation/`)."""
    env = os.environ.get(ENV_ROOT)
    if env:
        root = Path(env).expanduser().resolve()
        if not (root / "simulation" / "scripts" / "auvsim").is_dir():
            raise FileNotFoundError(f"{ENV_ROOT}={env} is not the root of this repository")
        return root
    return Path(__file__).resolve().parents[3]


def simulation_root():
    """Data directory of the simulator, `<repo>/simulation`."""
    return repo_root() / "simulation"


def data_path(relative, data_root=None):
    """Absolute path of a file whose name is relative to the data directory."""
    return (Path(data_root) if data_root else simulation_root()) / relative


def relative_to_data(path, data_root=None):
    """Name of a file relative to the data directory, with forward slashes (as used in .scn)."""
    root = (Path(data_root) if data_root else simulation_root()).resolve()
    return Path(path).resolve().relative_to(root).as_posix()


def read_yaml(path):
    """Content of a YAML file."""
    with open(path, encoding="utf-8") as stream:
        return yaml.load(stream, Loader=YAML_LOADER)


def write_text(path, text):
    """Write UTF-8 text with LF line ends on every platform; creates missing folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
    return path
