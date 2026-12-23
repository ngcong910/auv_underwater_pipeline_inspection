"""Environment profiles: water, lighting, currents, deployment and sensor sets.

A profile is a small YAML file in simulation/environment/<kind>/.  This module reads and checks
them and holds the two pieces of maths they need: the optical table of the simulator and the
time-varying current.  It does not need ROS; the ROS environment node imports CurrentModel.
"""

import math
import random
import struct
from pathlib import Path

from . import paths

FOLDERS = {"water": "water", "lighting": "lighting", "current": "currents",
           "deployment": "deployment", "sensors": "sensors"}
JERLOV_TABLE = "stonefish/Library/shaders/jerlov.dat"
# Between these values the water of the simulator is clearer than at 0.46 (table rows 29 to 41), so
# a higher number would not mean more turbid water there.
FORBIDDEN_JERLOV = (0.4604, 0.650)
MAX_CURRENT = 0.4              # [m/s]
SENSOR_NAMES = ("imu", "pressure", "dvl", "odometry", "camera", "segmentation", "depth", "fls")
VISION_SENSORS = ("camera", "segmentation", "depth", "fls")
EXPOSURE_MODES = ("auto", "fixed", "capped")


class ProfileError(ValueError):
    """A profile is missing or contains an invalid value."""


# --------------------------------------------------------------------------- files
def profile_folder(kind, data_root=None):
    """Folder of the profiles of one kind (water, lighting, current, deployment, sensors)."""
    if kind not in FOLDERS:
        raise ProfileError(f"unknown profile kind '{kind}', use {', '.join(FOLDERS)}")
    return paths.data_path(Path("environment") / FOLDERS[kind], data_root)


def profile_names(kind, data_root=None):
    """Sorted names of the available profiles of one kind."""
    return sorted(p.stem for p in profile_folder(kind, data_root).glob("*.yaml"))


def load_profile(kind, name, data_root=None):
    """Read and check one profile; returns a dictionary with its `name`."""
    path = profile_folder(kind, data_root) / f"{name}.yaml"
    if not path.is_file():
        raise ProfileError(f"no {kind} profile '{name}', available: "
                           + ", ".join(profile_names(kind, data_root)))
    profile = paths.read_yaml(path)
    if profile.get("name") != name:
        raise ProfileError(f"{path}: name must be '{name}'")
    check_profile(kind, profile)
    return profile


def _number(profile, key, low, high):
    value = profile
    for part in key.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value) or not low <= value <= high:
        raise ProfileError(f"profile '{profile.get('name')}': {key} must be a number between "
                           f"{low} and {high}, got {value!r}")
    return float(value)


def check_profile(kind, profile):
    """Raise ProfileError if a value is missing or out of range."""
    name = profile.get("name")
    if kind == "water":
        jerlov = _number(profile, "jerlov", 0.0, 1.0)
        if FORBIDDEN_JERLOV[0] < jerlov < FORBIDDEN_JERLOV[1]:
            raise ProfileError(f"profile '{name}': jerlov {jerlov} lies in the range "
                               f"{FORBIDDEN_JERLOV} where the simulator water gets clearer again")
        _number(profile, "density_kg_m3", 990.0, 1050.0)
        _number(profile, "temperature_c", -2.0, 40.0)
        if not isinstance(profile.get("particles"), bool):
            raise ProfileError(f"profile '{name}': particles must be true or false")
    elif kind == "lighting":
        _number(profile, "sun.azimuth_deg", -180.0, 180.0)
        _number(profile, "sun.elevation_deg", -90.0, 90.0)
        _number(profile, "lamps.cone_deg", 5.0, 80.0)
        _number(profile, "lamps.scale.left", 0.0, 100.0)
        _number(profile, "lamps.scale.right", 0.0, 100.0)
        _number(profile, "exposure_ev", -10.0, 10.0)
        if profile.get("exposure_mode") not in EXPOSURE_MODES:
            raise ProfileError(f"profile '{name}': exposure_mode must be one of "
                               + ", ".join(EXPOSURE_MODES))
        if profile["exposure_mode"] != "auto":
            _number(profile, "exposure_value", 1e-6, 1.0)
    elif kind == "current":
        model = CurrentModel(profile)
        if model.max_speed() > MAX_CURRENT + 1e-9:
            raise ProfileError(f"profile '{name}': the current can reach "
                               f"{model.max_speed():.2f} m/s, the limit is {MAX_CURRENT} m/s")
    elif kind == "deployment":
        for key, low, high in (("along_m", -100.0, 2000.0), ("right_m", -100.0, 100.0),
                               ("roll_deg", -180.0, 180.0), ("pitch_deg", -89.0, 89.0),
                               ("heading_offset_deg", -180.0, 180.0)):
            _number(profile, key, low, high)
        depth = profile.get("depth", {})
        limits = {"below_surface_m": (0.0, 1000.0), "water_depth_fraction": (0.0, 1.0),
                  "above_pipe_axis_m": (0.0, 1000.0)}
        if len(depth) != 1 or next(iter(depth)) not in limits:
            raise ProfileError(f"profile '{name}': depth needs exactly one of "
                               + ", ".join(limits))
        key = next(iter(depth))
        _number(profile, f"depth.{key}", *limits[key])
    elif kind == "sensors":
        for sensor in SENSOR_NAMES:
            if not isinstance(profile.get(sensor, {}).get("enabled"), bool):
                raise ProfileError(f"profile '{name}': {sensor}.enabled must be true or false")
            if profile[sensor]["enabled"]:
                _number(profile, f"{sensor}.rate_hz", 0.1, 1000.0)
        if not isinstance(profile.get("lamps", {}).get("enabled"), bool):
            raise ProfileError(f"profile '{name}': lamps.enabled must be true or false")
        if profile.setdefault("world_meshes", "full") not in ("full", "collision"):
            raise ProfileError(f"profile '{name}': world_meshes must be full or collision")
    else:
        raise ProfileError(f"unknown profile kind '{kind}'")


# --------------------------------------------------------------------------- water optics
def read_jerlov_table(path=None):
    """Absorption and scattering tables of the simulator: two lists of 64 rows (r, g, b) [1/m].

    jerlov.dat holds 2 x 64 x 3 little-endian 32-bit floats, first absorption, then scattering.
    """
    raw = Path(path or paths.data_path(JERLOV_TABLE)).read_bytes()
    if len(raw) != 2 * 64 * 3 * 4:
        raise ValueError("jerlov.dat has an unexpected size")
    flat = struct.unpack("<384f", raw)
    rows = [flat[i:i + 3] for i in range(0, 384, 3)]
    return rows[:64], rows[64:]


def water_optics(jerlov, table=None):
    """(absorption, scattering) for red, green and blue [1/m] as the renderer interpolates them."""
    absorption, scattering = table or read_jerlov_table()
    position = 63.0 * min(max(float(jerlov), 0.0), 1.0)
    row = min(int(position), 62)
    part = position - row
    return tuple([low + part * (high - low) for low, high in zip(values[row], values[row + 1])]
                 for values in (absorption, scattering))


def attenuation(jerlov, table=None):
    """Beam attenuation, absorption + scattering, for red, green and blue [1/m]."""
    absorption, scattering = water_optics(jerlov, table)
    return [a + b for a, b in zip(absorption, scattering)]


def visibility_2pct(jerlov, table=None):
    """Distance [m] at which the contrast of a black target falls to 2 % (green channel)."""
    return 3.912 / attenuation(jerlov, table)[1]


# --------------------------------------------------------------------------- currents
class CurrentModel:
    """Velocity of the water as a function of time, world NED [m/s].

    Two models exist: `constant` and `sum_of_sines` (a mean plus slow sine waves whose phases come
    from `seed`).  With `relative_to: pipeline` the x axis of the numbers points along the
    pipeline at its start and y to its right; with `relative_to: ned` they are north and east.
    """

    def __init__(self, profile, pipeline_heading_deg=0.0):
        self.name = profile.get("name", "")
        self.mean = self._vector(profile, "velocity_m_s")
        self.model = profile.get("model")
        relative = profile.get("relative_to")
        if self.model not in ("constant", "sum_of_sines") or relative not in ("ned", "pipeline"):
            raise ProfileError(f"profile '{self.name}': model must be constant or sum_of_sines "
                               "and relative_to must be ned or pipeline")
        self.heading = math.radians(pipeline_heading_deg) if relative == "pipeline" else 0.0
        self.waves = []
        if self.model == "sum_of_sines":
            generator = random.Random(int(profile["seed"]))
            for wave in profile["waves"]:
                amplitude = self._vector(wave, "amplitude_m_s")
                period = _number({"name": self.name, **wave}, "period_s", 1.0, 100000.0)
                self.waves.append((amplitude, 2.0 * math.pi / period,
                                   [2.0 * math.pi * generator.random() for _ in range(3)]))

    def _vector(self, data, key):
        values = data.get(key)
        if not isinstance(values, (list, tuple)) or len(values) != 3 \
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
            raise ProfileError(f"profile '{self.name}': {key} needs three numbers")
        return [float(v) for v in values]

    def velocity(self, time_s=0.0):
        """(north, east, down) velocity [m/s] at a time in seconds."""
        v = list(self.mean)
        for amplitude, rate, phases in self.waves:
            for i in range(3):
                v[i] += amplitude[i] * math.sin(rate * time_s + phases[i])
        c, s = math.cos(self.heading), math.sin(self.heading)
        return c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]

    def max_speed(self):
        """Upper bound of the speed over all times [m/s]."""
        reach = [abs(m) + sum(abs(a[i]) for a, _, _ in self.waves)
                 for i, m in enumerate(self.mean)]
        return math.sqrt(sum(r * r for r in reach))

    @property
    def is_constant(self):
        """True if the velocity does not change with time."""
        return not self.waves
