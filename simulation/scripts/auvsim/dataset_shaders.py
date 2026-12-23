"""Copy of the Stonefish shader folder with the distance law of the lamps corrected.

``lighting.frag`` of Stonefish 1.6 (and of the upstream repository) computes the inverse square law
as ``1.0/dist*dist``, which is always 1: light from lamps on surfaces does not get weaker with
distance, while the light scattered in the water does.  The library stays as it is; the corrected
copy is selected with the environment variable STONEFISH_SHADER_PATH.
"""

import hashlib
import json
import shutil
from pathlib import Path

from .dataset_common import DatasetError, write_json

SHADER = "lighting.frag"
MARKER = "shader_overlay.json"
REPLACEMENTS = (
    ("float attenuation = 1.0/dist*dist;", "float attenuation = 1.0/(dist*dist);"),
    ("float attenuation = 1.0/distance*distance;", "float attenuation = 1.0/(distance*distance);"),
)


def default_source():
    """Shader folder of the library inside this repository."""
    from . import paths
    return paths.simulation_root() / "stonefish" / "Library" / "shaders"


def folder_hash(folder):
    """SHA-256 over names and contents of all files of a shader folder (without the marker)."""
    digest = hashlib.sha256()
    for path in sorted(Path(folder).iterdir(), key=lambda p: p.name):
        if path.is_file() and path.name != MARKER:
            digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def corrected(text):
    """Shader text with the two attenuation lines corrected; both must be found exactly once."""
    for old, new in REPLACEMENTS:
        if text.count(old) != 1:
            raise DatasetError(f"{SHADER}: expected exactly one '{old}', found {text.count(old)}; "
                               "the library version is not the one this correction was written for")
        text = text.replace(old, new)
    return text


def make_overlay(target, source=None):
    """Create or refresh the corrected copy; returns its description (path, hashes, changes)."""
    source, target = Path(source or default_source()), Path(target)
    if not (source / SHADER).is_file():
        raise DatasetError(f"{source} is not a Stonefish shader folder ({SHADER} is missing)")
    if target.resolve() == source.resolve():
        raise DatasetError("the overlay must be another folder than the original shaders")
    original = (source / SHADER).read_bytes().decode("utf-8")
    fixed = corrected(original)
    if target.exists() and any(target.iterdir()) and not (target / MARKER).is_file():
        raise DatasetError(f"{target} exists and is not a shader overlay; choose another folder")
    shutil.copytree(source, target, dirs_exist_ok=True)
    (target / SHADER).write_bytes(fixed.encode("utf-8"))
    changed = [(a, b) for a, b in zip(original.splitlines(), fixed.splitlines()) if a != b]
    if len(changed) != len(REPLACEMENTS) or (target / SHADER).read_bytes().decode("utf-8") != fixed:
        raise DatasetError(f"{target / SHADER}: the correction was not written completely")
    info = {"name": "lamp_inverse_square", "file": SHADER,
            "changes": [{"before": a.strip(), "after": b.strip()} for a, b in changed],
            "source_sha256": folder_hash(source), "overlay_sha256": folder_hash(target)}
    write_json(target / MARKER, info)
    return {**info, "path": target.resolve().as_posix()}


def read_overlay(folder):
    """Description stored in an overlay folder."""
    path = Path(folder) / MARKER
    if not path.is_file():
        raise DatasetError(f"{folder} is not a shader overlay made by make_shader_overlay.py")
    return json.loads(path.read_text(encoding="utf-8"))
