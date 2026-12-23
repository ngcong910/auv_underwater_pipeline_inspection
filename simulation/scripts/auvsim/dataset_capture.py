"""Runs `auv_sim_tool capture` for a pose plan and turns its raw output into image pairs.

Every sample gets two pictures of exactly the same pose: one in the degraded condition drawn from
CONDITION_TABLE and one in the reference condition (clear water, high sun, normal lamps, no
particles).  Lamp power cannot change while the simulator runs, so samples are captured once per
lamp set; pose, geometry and camera are the same in all runs.
"""

import datetime
import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import dataset_shaders, environment, geometry, paths
from .dataset_common import (CAMERA_COLUMNS, POSE_COLUMNS, Camera, DatasetError, downsample_linear,
                             luminance, read_csv, read_json, read_png, rounded, sha256, write_csv,
                             write_json, write_png)

RECORD_VERSION = 1
REFERENCE = "reference"
REFERENCE_WATER, REFERENCE_LIGHTING = "clear", "reference_rig"
# Light of the reference picture.  High sun is no favourable light here: at 12 to 30 m depth the
# simulated water has absorbed all red, and the picture becomes monochrome blue.  The reference is a
# controlled observation instead: weak daylight as fill, and the two vehicle lamps at their places
# and with their direction, but 20 times brighter and with a cone that covers the whole picture.
# The light comes from the same side as in the degraded picture, so the shading is comparable.
# Such lamps are a tool of the dataset, not a feature of the vehicle.
REFERENCE_RIG = {"sun": {"azimuth_deg": 35.0, "elevation_deg": 8.0}, "exposure_mode": "capped",
                 "exposure_value": 0.004, "exposure_ev": 0.8, "lumens": 60000.0, "cone_deg": 86.0}
# Suspended particles: many small specks, more of them in more turbid water (assumptions chosen by
# eye; the simulator only offers one population of equal brightness around the camera).
PARTICLE_COUNT, PARTICLE_RADIUS_M, PARTICLE_HALF_SIZE_M = 30000, 3.0, (0.0005, 0.003)
PARTICLE_SHARE = {"coastal_mild": 0.35, "coastal": 0.5, "turbid": 0.7, "very_turbid": 0.85, "extreme": 1.0}
CONDITION_COLUMNS = ("name", "jerlov", "particles", "sun_azimuth_deg", "sun_elevation_deg",
                     "exposure_ev", "settle_frames", "exposure_mode", "exposure_value")
LAMP_COLUMNS = ("name", "x", "y", "z", "roll", "pitch", "yaw", "radius_m", "cone_deg", "lumens",
                "color_temperature_k")
TOOL_ENVIRONMENT = {"STONEFISH_TEX_COMPRESS": "0", "STONEFISH_TEX_LAZY": "1",
                    "STONEFISH_TEX_DEDUP": "1"}

# Degraded conditions: (water profile, lighting profile, weight, largest distance to the pipe [m]).
# The limits were chosen by looking at renders of every combination on the 30 m deep line: beyond
# them the picture is a plain grey veil without any trace of the pipe, which teaches nothing.
# Narrow lamps are used only in the clearer waters; in turbid water the simulator shows just two
# bright beams.  Clear water with weak light stands for "dark and blue, but not turbid".
_LIGHT = ("daylight", "low_ambient", "very_low_ambient", "uneven_lamps")
CONDITION_TABLE = (
    ("clear", "daylight", 0.6, None), ("clear", "low_ambient", 0.8, None),
    ("clear", "very_low_ambient", 0.8, None),
    *(("coastal_mild", light, 1.0, None) for light in _LIGHT), ("coastal_mild", "harsh_lamp", 0.8, 1.8),
    *(("coastal", light, 1.0, 2.2) for light in _LIGHT), ("coastal", "harsh_lamp", 0.8, 1.5),
    *(("turbid", light, 1.0, 1.5) for light in _LIGHT),
    *(("very_turbid", light, 0.8, 1.2) for light in _LIGHT),
    *(("extreme", light, 0.5, 0.95) for light in _LIGHT))


# ------------------------------------------------------------------------------------ conditions
def condition_name(water, lighting):
    """Name of a condition, also used as folder name by the capture tool."""
    return f"{water}__{lighting}"


def assign_conditions(poses, table, seed):
    """Condition (water, lighting) per sample, balanced over the table.

    Samples are served in plan order, so a shorter run gets the same conditions as the first part
    of a long one.
    """
    generator = np.random.default_rng([int(seed), 7919])
    used, out = Counter(), {}
    for pose in poses:
        distance = pose.get("distance_m")
        allowed = [row for row in table if row[3] is None or distance is None or distance <= row[3]]
        if not allowed:
            raise DatasetError(f"no condition of the table allows a distance of {distance} m")
        noise = generator.random(len(allowed))
        row = min(zip(allowed, noise), key=lambda item: ((used[item[0][:2]] + 0.7 * item[1])
                                                         / item[0][2]))[0]
        used[row[:2]] += 1
        out[pose["sample_id"]] = row[:2]
    return out


class Conditions:
    """Water and lighting profiles, lamp sets and the rows of conditions.csv."""

    def __init__(self, names, rig_folder):
        self.rig = Path(rig_folder)
        self.water, self.lighting, self.lamps = {}, {}, {}
        wanted = set(names) | {(REFERENCE_WATER, REFERENCE_LIGHTING)}
        for water, lighting in sorted(wanted):
            self.water.setdefault(water, environment.load_profile("water", water))
            if lighting == REFERENCE_LIGHTING:
                self.lighting[lighting] = REFERENCE_RIG
                self.lamps[lighting] = self._reference_rows()
            else:
                self.lighting.setdefault(lighting, environment.load_profile("lighting", lighting))
                self.lamps.setdefault(lighting, self._lamp_rows(self.lighting[lighting]))

    def _lamp_rows(self, profile):
        lamps = profile["lamps"]
        rows = read_csv(self.rig / f"lamps_{lamps.get('mount', 'boom')}.csv", LAMP_COLUMNS)
        out = []
        for row in rows:
            side = "left" if "left" in row["name"] else "right"
            row = dict(row, cone_deg=float(lamps["cone_deg"]),
                       lumens=float(row["lumens"]) * float(lamps["scale"][side]))
            if row["lumens"] <= 0.0:         # a switched-off lamp would shift the shadow layers
                row["lumens"] = 1e-3
            out.append({k: row[k] if k == "name" else float(row[k]) for k in LAMP_COLUMNS})
        return out

    def _reference_rows(self):
        """The lamps of the vehicle with the light flux and cone of the reference rig."""
        return [{**{k: row[k] if k == "name" else float(row[k]) for k in LAMP_COLUMNS},
                 "cone_deg": REFERENCE_RIG["cone_deg"], "lumens": REFERENCE_RIG["lumens"]}
                for row in read_csv(self.rig / "lamps_boom.csv", LAMP_COLUMNS)]

    def lamp_key(self, lighting):
        """Lighting profiles with the same lamps share one simulator run."""
        return json.dumps(self.lamps[lighting], sort_keys=True)

    def particle_share(self, name, water):
        """Share of PARTICLE_COUNT that is visible in a condition."""
        if name == REFERENCE or not self.water[water]["particles"]:
            return 0.0
        return PARTICLE_SHARE.get(water, 0.6)

    def row(self, name, water, lighting):
        """Row of conditions.csv."""
        optics, light = self.water[water], self.lighting[lighting]
        return [name, optics["jerlov"], self.particle_share(name, water), light["sun"]["azimuth_deg"],
                light["sun"]["elevation_deg"], light["exposure_ev"], 0, light["exposure_mode"],
                light.get("exposure_value", 0.0) if light["exposure_mode"] != "auto" else 0.0]

    def describe(self, name, water, lighting):
        """Condition in the form that is stored with the sample."""
        optics, light = self.water[water], self.lighting[lighting]
        absorption, scattering = environment.water_optics(optics["jerlov"])
        return rounded({
            "name": name,
            "water": {"profile": water, "jerlov": optics["jerlov"],
                      "particle_count": int(round(self.particle_share(name, water) * PARTICLE_COUNT)),
                      "absorption_rgb_per_m": list(absorption),
                      "scattering_rgb_per_m": list(scattering),
                      "attenuation_rgb_per_m": environment.attenuation(optics["jerlov"]),
                      "visibility_2pct_m": environment.visibility_2pct(optics["jerlov"])},
            "lighting": {"profile": lighting, "sun_azimuth_deg": light["sun"]["azimuth_deg"],
                         "sun_elevation_deg": light["sun"]["elevation_deg"],
                         "exposure_mode": light["exposure_mode"], "exposure_ev": light["exposure_ev"],
                         "exposure_limit": light.get("exposure_value"),
                         "lamps": self.lamps[lighting]}}, 9)


# ------------------------------------------------------------------------------------ tool
def find_tool(path=None):
    """Path of auv_sim_tool: argument, AUV_SIM_TOOL, or the usual build folders."""
    candidates = [path, os.environ.get("AUV_SIM_TOOL")]
    folder = paths.simulation_root() / "scripts" / "sim_tool"
    for build in ("build", "build_win", "build-release"):
        candidates += [folder / build / "auv_sim_tool", folder / build / "auv_sim_tool.exe"]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    if path:
        raise DatasetError(f"{path} does not exist")
    raise DatasetError("auv_sim_tool was not found; build simulation/scripts/sim_tool or give --tool")


def split_command(text):
    """Command prefix as a list; use forward slashes in paths."""
    return shlex.split(text) if text else []


def tool_info(tool):
    """Hashes of the simulator program and library, so that a dataset names its renderer."""
    tool = Path(tool)
    info = {"tool": tool.name, "tool_sha256": sha256(tool), "library": None, "library_sha256": None}
    for name in ("libStonefish_test.dll", "libStonefish.dll", "Stonefish.dll"):
        if (tool.parent / name).is_file():
            info.update(library=name, library_sha256=sha256(tool.parent / name))
            break
    return info


def honours_shader_path(tool):
    """False when the library next to the program is known to ignore STONEFISH_SHADER_PATH."""
    for name in ("libStonefish_test.dll", "libStonefish.dll", "Stonefish.dll"):
        library = Path(tool).parent / name
        if library.is_file():
            return b"STONEFISH_SHADER_PATH" in library.read_bytes()
    return True


class Runner:
    """Calls the capture tool."""

    def __init__(self, tool, prefix, shader_path, options, data_root):
        self.command = [*split_command(prefix), *(tool if isinstance(tool, list) else [str(tool)])]
        self.options, self.data_root = options, Path(data_root)
        self.environment = dict(os.environ, **{k: os.environ.get(k, v) for k, v in
                                               TOOL_ENVIRONMENT.items()})
        self.environment.pop("STONEFISH_SHADER_PATH", None)
        if shader_path:
            self.environment["STONEFISH_SHADER_PATH"] = str(shader_path)

    def capture(self, folder, scenario, labels):
        """Run the tool on the CSV files in `folder`; output goes to folder/out."""
        out = folder / "out"
        command = [*self.command, "capture", "--data", self.data_root.as_posix(),
                   "--scenario", Path(scenario).as_posix(), "--jobs", (folder / "jobs.csv").as_posix(),
                   "--conditions", (folder / "conditions.csv").as_posix(),
                   "--camera", (folder / "camera.csv").as_posix(),
                   "--lamps", (folder / "lamps.csv").as_posix(), "--out", out.as_posix()]
        for name, value in self.options.items():
            command += [f"--{name}", str(value)]
        if not labels:
            command.append("--no-labels")
        for attempt in range(2):         # a virus scanner can block a new program or file for a moment
            with open(folder / "tool.log", "w", encoding="utf-8", newline="\n") as log:
                log.write(" ".join(shlex.quote(part) for part in command) + "\n")
                log.flush()
                code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                      env=self.environment, check=False).returncode
            if code == 0:
                break
            if attempt == 0:
                time.sleep(5.0)
        if code != 0:
            lines = (folder / "tool.log").read_text(encoding="utf-8", errors="replace").splitlines()
            raise DatasetError(f"the capture tool ended with code {code}, see {folder / 'tool.log'}\n  "
                               + "\n  ".join(lines[-12:]))
        return out


# ------------------------------------------------------------------------------------ capture
def pose_error(row, camera, pose):
    """Differences between the requested and the reported camera pose: metres and degrees."""
    centre, rotation = camera.world_pose([pose[k] for k in "xyz"],
                                         [pose[k] for k in ("roll", "pitch", "yaw")])
    found, matrix = logged_pose(row)
    turn = 0.5 * (np.trace(rotation @ matrix.T) - 1.0)
    chord = np.linalg.norm(rotation - matrix) / math.sqrt(2.0)     # exact for small angles
    angle = 2.0 * math.asin(min(1.0, 0.5 * chord)) if turn > 0.9 else math.acos(max(-1.0, min(1.0, turn)))
    return float(np.linalg.norm(found - centre)), math.degrees(angle)


def logged_pose(row):
    """Camera position and camera-to-world matrix from a row of capture_log.csv."""
    def pick(*options):
        for names in options:
            if all(name in row for name in names):
                return [float(row[name]) for name in names]
        raise DatasetError("capture_log.csv has no columns for the camera pose: "
                           + ", ".join(row))
    position = pick(("cam_x", "cam_y", "cam_z"), ("camera_x", "camera_y", "camera_z"))
    matrix = pick([f"r{i}{j}" for i in range(3) for j in range(3)],
                  [f"r{i}{j}" for i in range(1, 4) for j in range(1, 4)],
                  [f"cam_r{i}{j}" for i in range(3) for j in range(3)])
    return np.array(position), np.array(matrix).reshape(3, 3)


def write_inputs(folder, camera, lamps, conditions, jobs):
    """CSV files of one tool run."""
    write_csv(folder / "camera.csv", CAMERA_COLUMNS, [camera.row()])
    write_csv(folder / "lamps.csv", LAMP_COLUMNS, [[lamp[k] for k in LAMP_COLUMNS] for lamp in lamps])
    write_csv(folder / "conditions.csv", CONDITION_COLUMNS, conditions)
    write_csv(folder / "jobs.csv", ("sample_id", *POSE_COLUMNS, "conditions"),
              [[pose["sample_id"], *(repr(float(pose["pose"][k])) for k in POSE_COLUMNS), names]
               for pose, names in jobs])


def _convert(task):
    """Worker: raw picture of the tool to the final PNG; returns its mean luminance."""
    source, target, scale = task
    image = read_png(source, "RGB")
    if scale > 1:
        image = downsample_linear(image, scale)
    write_png(target, image)
    return float(luminance(image).mean())


class Capture:
    """Captures the samples of a plan into a dataset folder."""

    def __init__(self, layout, plan, runner, scenario, conditions, assignment, render, workers=4,
                 keep_raw=False, say=print):
        self.layout, self.plan, self.runner = layout, plan, runner
        self.scenario, self.conditions, self.assignment = scenario, conditions, assignment
        self.render, self.workers, self.keep_raw, self.say = render, workers, keep_raw, say
        self.camera = Camera.from_dict(plan["camera"])
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = f"{plan['scene']}_{stamp}"
        self.folder = layout.runs / self.run_id
        self.batches = 0

    def start(self, info):
        """Create the run folder and store everything the run depends on."""
        self.folder.mkdir(parents=True, exist_ok=False)
        write_json(self.folder / "plan.json", self.plan)
        shutil.copyfile(self.scenario, self.folder / "scene.scn")
        write_json(self.folder / "run.json", info)

    def batch(self, poses):
        """Capture, convert and record one group of samples; returns their ids."""
        self.batches += 1
        root = self.folder / f"batch_{self.batches:03d}"
        normal = self.conditions.lamp_key(REFERENCE_LIGHTING)
        groups = {normal: [(pose, [REFERENCE]) for pose in poses]}
        for pose in poses:
            water, lighting = self.assignment[pose["sample_id"]]
            key = self.conditions.lamp_key(lighting)
            name = condition_name(water, lighting)
            if key == normal:
                next(names for other, names in groups[normal] if other is pose).append(name)
            else:
                groups.setdefault(key, []).append((pose, [name]))
        logs = {}
        objects = None
        for number, (key, jobs) in enumerate(groups.items()):
            folder = root / f"lamps_{number}"
            folder.mkdir(parents=True)
            used = {(REFERENCE_WATER, REFERENCE_LIGHTING, REFERENCE)} if key == normal else set()
            used |= {(*self.assignment[pose["sample_id"]], names[-1]) for pose, names in jobs
                     if names[-1] != REFERENCE}
            rows = [self.conditions.row(name, water, lighting) for water, lighting, name in sorted(used)]
            write_inputs(folder, self.camera, json.loads(key), rows,
                         [(pose, "|".join(names)) for pose, names in jobs])
            out = self.runner.capture(folder, self.scenario, labels=key == normal)
            if (out / "capture_info.json").is_file():
                self.render["graphics"] = read_json(out / "capture_info.json").get("gl_renderer")
            for row in read_csv(out / "capture_log.csv", ("sample_id", "condition")):
                logs[row["sample_id"], row["condition"]] = (row, out / row["condition"]
                                                            / f"{row['sample_id']}.png")
            if key == normal:
                objects = {int(r["object_id"]): r["entity_name"]
                           for r in read_csv(out / "objects.csv", ("object_id", "entity_name"))}
                labels = out
        self._finish(poses, logs, objects, labels)
        if not self.keep_raw:
            for folder in root.glob("lamps_*/out"):
                shutil.rmtree(folder)
        return [pose["sample_id"] for pose in poses]

    def _finish(self, poses, logs, objects, labels):
        objects_name = self._store_objects(objects)
        tasks, plan = [], []
        for pose in poses:
            sample = pose["sample_id"]
            name = condition_name(*self.assignment[sample])
            entry = {}
            for kind, condition in (("degraded", name), ("reference", REFERENCE)):
                if (sample, condition) not in logs:
                    raise DatasetError(f"the tool did not save {sample} in condition {condition}")
                row, picture = logs[sample, condition]
                metres, degrees = pose_error(row, self.camera, pose["pose"])
                if metres > 1e-3 or degrees > 0.01:
                    raise DatasetError(f"sample {sample}, {condition}: the camera was {metres * 1e3:.2f} mm "
                                       f"and {degrees:.4f} deg away from the requested pose")
                entry[kind] = (row, metres, degrees)
                tasks.append((picture, getattr(self.layout, kind)(sample), int(self.render["rgb_scale"])))
            plan.append((pose, name, entry))
        for sample in (pose["sample_id"] for pose in poses):
            for source, target in ((labels / "labels", self.layout.label_ids(sample)),
                                   (labels / "depth", self.layout.depth(sample))):
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(source / f"{sample}.png", target)
        if self.workers > 1 and len(tasks) > 2:
            with ProcessPoolExecutor(self.workers) as pool:
                means = list(pool.map(_convert, tasks))
        else:
            means = [_convert(task) for task in tasks]
        for k, (pose, name, entry) in enumerate(plan):
            self._record(pose, name, entry, means[2 * k:2 * k + 2], objects_name)

    def _store_objects(self, objects):
        text = json.dumps(sorted(objects.items()))
        name = f"objects_{hashlib.sha256(text.encode()).hexdigest()[:12]}.json"
        path = self.layout.raw / name
        if not path.is_file():
            write_json(path, {str(k): v for k, v in sorted(objects.items())})
        return name

    def _record(self, pose, name, entry, means, objects_name):
        water, lighting = self.assignment[pose["sample_id"]]
        views = {}
        for kind, mean, condition in (
                ("degraded", means[0], self.conditions.describe(name, water, lighting)),
                ("reference", means[1], self.conditions.describe(REFERENCE, REFERENCE_WATER,
                                                                 REFERENCE_LIGHTING))):
            row, metres, degrees = entry[kind]
            position, matrix = logged_pose(row)
            views[kind] = {"condition": condition, "log": dict(row),
                           "camera_position_ned_m": rounded(position, 9),
                           "camera_rotation": rounded(matrix, 12),
                           "pose_error_m": metres, "pose_error_deg": degrees, "mean_luminance": round(mean, 6)}
        write_json(self.layout.record(pose["sample_id"]), {
            "format_version": RECORD_VERSION, "sample_id": pose["sample_id"],
            "scene": self.plan["scene"], "scene_seed": self.plan["scene_seed"],
            "generator_version": self.plan["generator_version"], "run_id": self.run_id,
            "plan_kind": self.plan["kind"], "plan_seed": self.plan["settings"].get("seed"),
            "plan": pose, "camera": self.plan["camera"], "views": views, "render": self.render,
            "objects": objects_name})


def recorded_conditions(layout, sample):
    """(water, lighting) a captured sample was rendered with, or None."""
    path = layout.record(sample)
    if not path.is_file():
        return None
    condition = read_json(path)["views"]["degraded"]["condition"]
    return condition["water"]["profile"], condition["lighting"]["profile"]


def prepare_overlay(layout, stock, tool):
    """Shader folder for the run and its description for the metadata."""
    if stock:
        return None, {"overlay": None, "note": "shaders of the library, lamp light without distance law"}
    if tool is not None and not honours_shader_path(tool):
        raise DatasetError("the Stonefish library next to the capture tool ignores STONEFISH_SHADER_PATH; "
                           "rebuild it from simulation/stonefish or use --stock-shaders")
    info = dataset_shaders.make_overlay(layout.runs / "shader_overlay")
    path = info.pop("path")
    return path, {"overlay": info["name"], "overlay_sha256": info["overlay_sha256"],
                  "source_sha256": info["source_sha256"], "note": "lamp light falls with 1/d^2"}


def rig_folder():
    """Folder with camera.csv and the lamp files of the vehicle."""
    return paths.simulation_root() / "vehicles" / "auv_white" / "rig"


def lamp_points(folder=None):
    """Lamp positions in the body frame, used as clearance points."""
    rows = read_csv(Path(folder or rig_folder()) / "lamps_boom.csv", LAMP_COLUMNS)
    return np.array([[float(row[k]) for k in "xyz"] for row in rows])


def check_same_scene(layout, scene):
    """Refuse to mix two versions of a pipeline in one dataset; store the catalogue once."""
    target = layout.catalog(scene.name)
    text = (scene.folder / "catalog.json").read_bytes()
    if target.is_file():
        if target.read_bytes() != text:
            raise DatasetError(f"{layout.root} already contains samples of another version of "
                               f"'{scene.name}'; use a new dataset folder")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(text)


def body_to_quaternion(rpy):
    """Unit quaternion (w, x, y, z) of the body attitude, positive w."""
    m = geometry.rpy_to_matrix(*rpy)
    w = 0.5 * math.sqrt(max(0.0, 1.0 + np.trace(m)))
    if w > 0.1:
        q = [w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w)]
    else:
        roll, pitch, yaw = (0.5 * a for a in rpy)
        cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch),
                                  math.cos(yaw), math.sin(yaw))
        q = [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
             cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]
    return [-x for x in q] if q[0] < 0 else q


def python_command():
    """The running interpreter, for tools that are Python scripts."""
    return [sys.executable, "-X", "utf8"]
