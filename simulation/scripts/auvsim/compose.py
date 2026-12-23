"""Scenario composer: pipeline + environment profiles + robot -> one flat Stonefish scenario.

The result contains no <include>, no $(find ...) and no ${...}; its file names are relative to the
data directory `simulation/`.  The ROS tags (<ros_publisher>, <ros_subscriber>, <ros_service>) are
read by stonefish_ros2 and ignored by the plain Stonefish parser, so the same file works in the
ROS simulator and in auv_sim_tool.
"""

import copy
import csv
import hashlib
import json
import math
import os
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from . import environment, geometry, paths, scn
from .vehicle import DEFAULT_VEHICLE, Vehicle, robot_element, vehicle_looks

SCENARIO_LIST = "scenarios/scenarios.yaml"
COMMON_SETTINGS = "environment/common.yaml"
PIPELINE_FOLDER = "assets/pipelines"
CURRENT_TOPIC = "/auv/environment/current_velocity"
COLLISION_STUB = "collision_stub.obj"    # physical mesh of bodies that exist only for the camera
MIN_CLEARANCE = 0.3            # smallest distance of the robot from surface and seabed [m]


class ComposeError(ValueError):
    """The scenario cannot be composed; the message says what to do."""


class MissingAssets(ComposeError):
    """The generated pipeline files do not exist yet.  `command` creates them."""

    def __init__(self, message, command):
        super().__init__(f"{message}\nCreate them with:\n  {command}")
        self.command = command


@dataclass
class Composition:
    """Result of compose().  str() and os.fspath() give the path of the written file."""

    scenario: str
    text: str
    profiles: dict                 # kind -> profile after the overrides
    pipeline: "Pipeline"
    robot_pose: dict               # position [m] and rpy [rad] in NED, or None without robot
    path: Path = None
    names: dict = field(default_factory=dict)      # kind -> profile name

    def __fspath__(self):
        if self.path is None:
            raise ComposeError("this composition was not written to a file")
        return str(self.path)

    def __str__(self):
        return str(self.path) if self.path is not None else f"<composition {self.scenario}>"


# --------------------------------------------------------------------------- pipeline assets
class Pipeline:
    """Files of the pipeline generator: fragment.xml, catalog.json and centerline.csv."""

    def __init__(self, name, data_root=None):
        self.name = name
        self.folder = paths.data_path(Path(PIPELINE_FOLDER) / name, data_root)
        fragment, catalog = self.folder / "fragment.xml", self.folder / "catalog.json"
        for path in (fragment, catalog):
            if not path.is_file():
                raise MissingAssets(
                    f"the generated files of the pipeline '{name}' are missing ({path})",
                    f"python simulation/scripts/generate_pipeline.py --preset {name}")
        self.fragment = ElementTree.parse(fragment).getroot()
        if self.fragment.tag != "fragment":
            raise ComposeError(f"{fragment}: the root element must be <fragment>")
        self.catalog = json.loads(catalog.read_text(encoding="utf-8"))
        try:
            start = self.catalog["start_frame"]
            self.start = np.array([float(start[k]) for k in "xyz"])
            self.heading = math.radians(float(start["heading_deg"]))
            self.water_depth = float(self.catalog["water_depth_m"])
        except (KeyError, TypeError, ValueError) as error:
            raise ComposeError(f"{catalog}: start_frame or water_depth_m is invalid "
                               f"({error!r})") from error
        self.points = self._read_centerline()

    def _read_centerline(self):
        path = self.folder / "centerline.csv"
        if not path.is_file():
            return None
        with open(path, encoding="utf-8", newline="") as stream:
            rows = [[float(row[k]) for k in ("s", "x", "y", "z", "tx", "ty")]
                    for row in csv.DictReader(stream)]
        return np.array(rows) if rows else None

    def frame_at(self, along):
        """(position of the pipe axis, heading [rad]) at the arc length `along` [m].

        Before the start (negative values) the line is continued straight and level.
        """
        if self.points is None or along <= 0.0:
            ahead = np.array([math.cos(self.heading), math.sin(self.heading), 0.0])
            return self.start + along * ahead, self.heading
        s = np.clip(along, self.points[0, 0], self.points[-1, 0])
        x, y, z, tx, ty = (float(np.interp(s, self.points[:, 0], self.points[:, k]))
                           for k in range(1, 6))
        return np.array([x, y, z]), math.atan2(ty, tx)


# --------------------------------------------------------------------------- settings
def scenario_list(data_root=None):
    """Content of scenarios/scenarios.yaml: {scenario: {pipeline, water, lighting, ...}}."""
    return paths.read_yaml(paths.data_path(SCENARIO_LIST, data_root))


def common_settings(data_root=None):
    """Content of environment/common.yaml."""
    return paths.read_yaml(paths.data_path(COMMON_SETTINGS, data_root))


def apply_override(settings, assignment):
    """Apply one "group.key=value" to the settings; unknown keys are refused."""
    key, separator, text = assignment.partition("=")
    parts = key.strip().split(".")
    if not separator or len(parts) < 2:
        raise ComposeError(f"'{assignment}': write group.key=value, for example water.jerlov=0.4")
    node = settings
    for i, part in enumerate(parts):
        if not isinstance(node, dict) or part not in node:
            known = ", ".join(sorted(node)) if isinstance(node, dict) else "nothing"
            raise ComposeError(f"'{assignment}': there is no '{'.'.join(parts[:i + 1])}', "
                               f"known here: {known}")
        if i + 1 < len(parts):
            node = node[part]
    node[parts[-1]] = yaml.safe_load(text)


# --------------------------------------------------------------------------- XML of the world
def _solver_element(root, solver):
    scn.comment(root, "Solver settings from environment/common.yaml")
    node = scn.element("solver", root)
    for key in ("erp", "stop_erp", "erp2", "global_damping", "global_friction"):
        scn.element(key, node, value=float(solver[key]))
    scn.element("sleeping_thresholds", node, **{k: float(v) for k, v in
                                                solver["sleeping_thresholds"].items()})
    scn.element("fluid_dynamics", node, prescaler=int(solver["fluid_dynamics_prescaler"]))


def _environment_element(root, common, water, lighting, current):
    node = scn.element("environment", root)
    scn.element("ned", node, latitude=common["ned_origin"]["latitude_deg"],
                longitude=common["ned_origin"]["longitude_deg"])
    ocean = scn.element("ocean", node)
    scn.element("water", ocean, density=water["density_kg_m3"], jerlov=water["jerlov"],
                temperature=water["temperature_c"])
    scn.element("waves", ocean, height=float(common["waves_height_m"]))
    scn.element("particles", ocean, enabled=water["particles"])
    scn.comment(ocean, "Without effect until the service enable_currents is called; "
                       "the topic changes the velocity (NED, m/s) while the simulator runs")
    field_node = scn.element("current", ocean, type="uniform")
    scn.element("velocity", field_node, xyz=[round(v, 6) + 0.0 for v in current.velocity(0.0)])
    scn.element("ros_subscriber", field_node, velocity=CURRENT_TOPIC)
    atmosphere = scn.element("atmosphere", node)
    scn.element("sun", atmosphere, azimuth=lighting["sun"]["azimuth_deg"],
                elevation=lighting["sun"]["elevation_deg"])


def _materials_element(root, common):
    node = scn.element("materials", root)
    for name, spec in common["materials"].items():
        scn.element("material", node, name=name, density=spec["density"],
                    restitution=spec["restitution"])
    table = scn.element("friction_table", node)
    for first, second, static, dynamic in common["friction"]:
        scn.element("friction", table, material1=first, material2=second, static=static,
                    dynamic=dynamic)


def _collision_bodies(statics):
    """Bodies as the physics needs them: without display meshes and without camera-only bodies."""
    kept = []
    for body in statics:
        mesh = body.find("physical/mesh")
        if mesh is not None and mesh.get("filename", "").endswith(COLLISION_STUB):
            continue
        body = copy.deepcopy(body)
        visual = body.find("visual")
        if visual is not None and mesh is not None:
            body.remove(visual)
        kept.append(body)
    return kept


def robot_pose(pipeline, deployment):
    """Start pose of the vehicle: {'position': [x, y, z], 'rpy': [roll, pitch, yaw]} in NED."""
    axis, heading = pipeline.frame_at(float(deployment["along_m"]))
    right = np.array([-math.sin(heading), math.cos(heading), 0.0])
    position = axis + float(deployment["right_m"]) * right
    (mode, value), = deployment["depth"].items()
    position[2] = {"below_surface_m": value, "water_depth_fraction": value * pipeline.water_depth,
                   "above_pipe_axis_m": axis[2] - value}[mode]
    if not MIN_CLEARANCE <= position[2] <= pipeline.water_depth - MIN_CLEARANCE:
        raise ComposeError(f"deployment '{deployment['name']}': depth {position[2]:.2f} m is not "
                           f"between surface and seabed ({pipeline.water_depth:.1f} m)")
    yaw = geometry.wrap_angle(heading + math.radians(deployment["heading_offset_deg"]))
    return {"position": [round(float(v), 4) + 0.0 for v in position],
            "rpy": [round(v, 6) + 0.0 for v in (math.radians(deployment["roll_deg"]),
                                                math.radians(deployment["pitch_deg"]), yaw)]}


def _header(name, names, overrides, pipeline, with_robot):
    lines = [f"Scenario '{name}'. GENERATED by simulation/scripts/compose_scenario.py, do not "
             "edit.", "File names are relative to the data directory simulation/.",
             "Profiles: " + ", ".join(f"{kind}={names[kind]}" for kind in environment.FOLDERS)]
    if overrides:
        lines.append("Changed values: " + ", ".join(overrides))
    if not with_robot:
        lines.append("World only, without the robot.")
    catalog = pipeline.catalog
    lines.append(f"Pipeline: {pipeline.name}, seed {catalog.get('seed')}, "
                 f"generator version {catalog.get('generator_version')}")
    return "\n".join(lines).replace("--", "- -")


def default_output(scenario, names, defaults, robot, overrides, data_root=None):
    """File in scenarios/generated/ whose name tells how the scenario differs from its defaults."""
    parts = [scenario] + [names[k] for k in environment.FOLDERS if names[k] != defaults[k]]
    if not robot:
        parts.append("world")
    if overrides:
        parts.append(hashlib.sha256("|".join(overrides).encode()).hexdigest()[:8])
    return paths.data_path(Path("scenarios/generated") / ("__".join(parts) + ".scn"), data_root)


# --------------------------------------------------------------------------- main function
def compose(scenario="development", water=None, lighting=None, current=None, deployment=None,
            sensors=None, robot=True, overrides=(), out=None, write=True, data_root=None):
    """Compose a scenario and write it to a file.

    :param scenario: entry of scenarios/scenarios.yaml (development or pipeline_1000m).
    :param water, lighting, current, deployment, sensors: profile names, None = default of the
        scenario.  See simulation/environment/.
    :param robot: False leaves the robot out (needed by the paired image capture); the sensor
        profile has no effect then.
    :param overrides: "group.key=value" strings applied after loading, for example
        ["water.jerlov=0.40", "deployment.right_m=2.0", "sensors.camera.rate_hz=5"].
    :param out: file to write; None = scenarios/generated/<name>.scn.
    :param write: False only returns the text.
    :param data_root: other data directory than <repo>/simulation (tests).
    :return: Composition; str(result) is the path of the file.
    :raises MissingAssets: the pipeline was not generated yet, the message has the command.
    :raises ComposeError, environment.ProfileError: wrong name or value.
    """
    known = scenario_list(data_root)
    if scenario not in known:
        raise ComposeError(f"unknown scenario '{scenario}', use {', '.join(known)}")
    defaults = known[scenario]
    chosen = {"water": water, "lighting": lighting, "current": current,
              "deployment": deployment, "sensors": sensors}
    names = {kind: name or defaults[kind] for kind, name in chosen.items()}
    settings = {kind: environment.load_profile(kind, name, data_root)
                for kind, name in names.items()}
    settings["common"] = common_settings(data_root)
    settings = copy.deepcopy(settings)
    overrides = [overrides] if isinstance(overrides, str) else list(overrides or [])
    for assignment in overrides:
        apply_override(settings, assignment)
    for kind in environment.FOLDERS:
        environment.check_profile(kind, settings[kind])

    pipeline = Pipeline(defaults["pipeline"], data_root)
    flow = environment.CurrentModel(settings["current"], math.degrees(pipeline.heading))

    root = scn.element("scenario")
    _solver_element(root, settings["common"]["solver"])
    _environment_element(root, settings["common"], settings["water"], settings["lighting"], flow)
    _materials_element(root, settings["common"])
    looks = scn.element("looks", root)
    for group in pipeline.fragment.findall("looks"):
        looks.extend(group.findall("look"))
    pose = None
    if robot:
        vehicle = Vehicle.load(paths.data_path(DEFAULT_VEHICLE, data_root))
        looks.extend(vehicle_looks(vehicle))
        pose = robot_pose(pipeline, settings["deployment"])
    bodies = [child for child in pipeline.fragment
              if child.tag != "looks" and isinstance(child.tag, str)]
    if robot and settings["sensors"]["world_meshes"] == "collision":
        bodies = _collision_bodies(bodies)
    root.extend(bodies)
    if robot:
        root.append(robot_element(vehicle, settings["sensors"], settings["lighting"],
                                  pose["position"], pose["rpy"]))
    problems = scn.check_scenario(root, data_root or paths.simulation_root())
    if problems:
        shown = "\n".join(f"  {p}" for p in problems[:20])
        more = f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else ""
        raise ComposeError(f"the scenario '{scenario}' has {len(problems)} problem(s):\n"
                           f"{shown}{more}")
    text = scn.to_text(root, _header(scenario, names, overrides, pipeline, robot))
    result = Composition(scenario, text, settings, pipeline, pose, None, names)
    if write:
        path = Path(out) if out else default_output(scenario, names, defaults, robot, overrides,
                                                    data_root)
        result.path = paths.write_text(Path(os.path.abspath(path)), text)
    return result


def committed_file(scenario, data_root=None):
    """Path of the committed scenario with the default profiles."""
    return paths.data_path(Path("scenarios") / f"{scenario}.scn", data_root)
