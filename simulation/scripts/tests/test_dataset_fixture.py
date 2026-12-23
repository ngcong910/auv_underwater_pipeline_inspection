"""A tiny pipeline scene and a stand-in for `auv_sim_tool capture` that needs no GPU.

The scene is a straight pipe on flat sand with a few defects.  The stand-in traces one ray per
sample with exact formulas, so it is an independent check of the projection, label and metadata
code, which works on the meshes and the catalogue instead.  Run as a program it takes the command
line of the real tool:

    FAKE_SCENE_DIR=<folder> python test_dataset_fixture.py capture --jobs jobs.csv ...
"""

import json
import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from auvsim import dataset_common as common  # noqa: E402
from auvsim import geometry, objio  # noqa: E402

RADIUS, LENGTH, HEADING, AXIS_DEPTH, SAND_BELOW_AXIS = 0.25, 24.0, 0.5, 10.0, 0.177
SECTION_LENGTH = 3.0
WELDS = {"pipe_weld_0000": 6.0, "pipe_weld_0001": 12.0, "pipe_weld_0002": 18.0}
JOINT = {"pipe_joint_0000": 12.5}
WELD_HALF, JOINT_HALF = 0.008, 0.15
# name: (s, theta [deg], points in mm (along s, around), opening in mm)
CRACKS = {
    "crack_0000": (4.5, 20.0, [(-150, 0), (-60, 8), (40, -6), (150, 3)], 4.0),
    "crack_0001": (10.2, -10.0, [(0, -120), (6, 0), (-4, 120)], 3.0),
    "crack_0002": (16.4, 35.0, [(-60, -10), (60, 12)], 0.5),
    "crack_0003": (21.0, 75.0, [(-90, 0), (90, 15)], 2.5)}
# name: (s, theta [deg], ellipses in mm: centre along s, centre around, half axes)
CORROSION = {
    "corrosion_0000": (7.3, -40.0, [(0, 0, 90, 60)]),
    "corrosion_0001": (14.2, 5.0, [(-40, 0, 14, 12), (0, 20, 9, 9), (38, -12, 18, 14)]),
    "corrosion_0002": (22.4, 60.0, [(0, 0, 60, 35)])}
STAINS = {"stain_0000": (2.0, 30.0, [(0, 0, 120, 50)])}


def axis_frame():
    """Start of the axis, tangent, up and right vectors."""
    tangent = np.array([math.cos(HEADING), math.sin(HEADING), 0.0])
    up = np.array([0.0, 0.0, -1.0])
    return np.array([0.0, 0.0, AXIS_DEPTH]), tangent, up, np.cross(tangent, up)


def surface(s, theta, offset=0.0):
    """Points and normals of the exact pipe surface."""
    start, tangent, up, right = axis_frame()
    s, theta = np.asarray(s, float), np.asarray(theta, float)
    normal = np.cos(theta)[..., None] * up + np.sin(theta)[..., None] * right
    return start + s[..., None] * tangent + (RADIUS + offset) * normal, normal


def _mesh(path, s, theta, faces, offset):
    points, normals = surface(np.asarray(s), np.asarray(theta), offset)
    mesh = objio.Mesh(points, np.zeros((len(points), 2)), normals, np.asarray(faces, dtype=np.int64))
    objio.write_obj(path, objio.orient(mesh))


def _strip(path, s0, theta0, points, width):
    """Label mesh of a crack: one quad per straight piece, mitred at the corners."""
    p = np.array(points, dtype=float)
    d = np.diff(p, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    t = np.vstack([d[:1], d[:-1] + d[1:], d[-1:]])
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    scale = 1.0 / np.concatenate([[1.0], (t[1:-1] * d[1:]).sum(1), [1.0]])
    n = np.stack([-t[:, 1], t[:, 0]], 1) * (0.5 * width * scale)[:, None]
    edge = np.vstack([p + n, p - n])
    k, faces = len(p), []
    for i in range(k - 1):
        faces += [(i, i + 1, k + i + 1), (i, k + i + 1, k + i)]
    _mesh(path, s0 + edge[:, 0] / 1000, theta0 + edge[:, 1] / (1000 * RADIUS), faces, 0.0007)


def _ellipses(path, s0, theta0, islands, offset=0.0007):
    s, theta, faces = [], [], []
    for x, y, a, b in islands:
        angle = np.linspace(0, 2 * math.pi, 72, endpoint=False)
        first = len(s)
        s += [x, *(x + a * np.cos(angle))]
        theta += [y, *(y + b * np.sin(angle))]
        faces += [(first, first + 1 + i, first + 1 + (i + 1) % 72) for i in range(72)]
    _mesh(path, s0 + np.array(s) / 1000, theta0 + np.array(theta) / (1000 * RADIUS), faces, offset)


def _ring(path, s0, s1, offset):
    angle = np.linspace(-math.pi, math.pi, 49)
    s = np.repeat([s0, s1], 49)
    faces = [f for i in range(48) for f in ((i, i + 1, 50 + i), (i, 50 + i, 49 + i))]
    _mesh(path, s, np.tile(angle, 2), faces, offset)


def make_scene(folder, seed=7):
    """Write catalog.json, centerline.csv, fragment.xml and the meshes; returns the folder."""
    folder = Path(folder)
    meshes = folder / "meshes"
    meshes.mkdir(parents=True, exist_ok=True)
    names = []
    count = int(round(LENGTH / SECTION_LENGTH))
    sections = []
    for k in range(count):
        name = f"pipe_section_{k:04d}"
        _ring(meshes / f"{name}.obj", k * SECTION_LENGTH, (k + 1) * SECTION_LENGTH, 0.0)
        sections.append({"id": k, "name": name, "kind": "straight", "s0_m": k * SECTION_LENGTH,
                         "s1_m": (k + 1) * SECTION_LENGTH})
        names.append(name)
    for table, half in ((WELDS, WELD_HALF), (JOINT, JOINT_HALF)):
        for name, s in table.items():
            _ring(meshes / f"{name}.obj", s - half, s + half, 0.001)
            names.append(name)
    defects = []
    for name, (s, theta, points, width) in CRACKS.items():
        _strip(meshes / f"{name}.obj", s, math.radians(theta), points, width)
        length = float(np.linalg.norm(np.diff(np.array(points, float), axis=0), axis=1).sum())
        line = [[s + x / 1000, theta + math.degrees(y / (1000 * RADIUS))] for x, y in points]
        defects.append(_defect(name, "crack", "hairline" if width < 1 else "longitudinal", s, theta,
                               length, width, length * width,
                               {"lines": [{"points": line, "widths_mm": [width] * len(points)}]}))
    for name, (s, theta, islands) in CORROSION.items():
        _ellipses(meshes / f"{name}.obj", s, math.radians(theta), islands)
        length = 2 * max(max(a, b) + abs(x) for x, _, a, b in islands)
        defects.append(_defect(name, "corrosion", "pitting" if len(islands) > 1 else "localized", s,
                               theta, length, 2 * max(b for *_, b in islands),
                               sum(math.pi * a * b for *_, a, b in islands), {}))
    for name, (s, theta, islands) in STAINS.items():
        _ellipses(meshes / f"{name}.obj", s, math.radians(theta), islands, 0.0005)
        names.append(name)
    names += [d["id"] for d in defects]
    x = np.linspace(-15.0, 40.0, 23)
    grid = np.stack(np.meshgrid(x, x, indexing="ij"), -1).reshape(-1, 2)
    sand = np.column_stack([grid, np.full(len(grid), AXIS_DEPTH + SAND_BELOW_AXIS)])
    up = np.tile([0.0, 0.0, -1.0], (len(sand), 1))
    objio.write_obj(meshes / "seabed_0000.obj",
                    objio.orient(objio.Mesh(sand, grid, up, objio.grid_faces(len(x), len(x)))))
    names.append("seabed_0000")
    static = []
    for name in names:
        file = (meshes / f"{name}.obj").resolve().as_posix()
        body = f'<mesh filename="{file}" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/>'
        static.append(f'<static name="{name}" type="model"><physical>{body}</physical>'
                      f'<visual>{body}</visual><material name="Steel"/><look name="plain"/>'
                      '<world_transform xyz="0 0 0" rpy="0 0 0"/></static>')
    (folder / "fragment.xml").write_text("<fragment><looks/>" + "\n".join(static) + "</fragment>",
                                         encoding="utf-8", newline="\n")
    start, tangent, up_vector, _ = axis_frame()
    rows = []
    for s in np.linspace(0.0, LENGTH, int(LENGTH / 0.5) + 1):
        kind = min(int(s / SECTION_LENGTH), count - 1)
        rows.append([s, *(start + s * tangent), *tangent, *up_vector, kind, "straight"])
    common.write_csv(folder / "centerline.csv", "s,x,y,z,tx,ty,tz,ux,uy,uz,section_id,kind".split(","),
                     rows)
    distractors = [{"id": n, "kind": "weld", "s_m": s, "theta_deg": 0.0} for n, s in WELDS.items()]
    distractors += [{"id": n, "kind": "joint", "s_m": s, "theta_deg": 0.0} for n, s in JOINT.items()]
    distractors += [{"id": n, "kind": "stain", "s_m": v[0], "theta_deg": v[1]} for n, v in STAINS.items()]
    common.write_json(folder / "catalog.json", {
        "name": "fixture", "seed": seed, "generator_version": "test", "length_m": LENGTH,
        "diameter_m": 2 * RADIUS, "water_depth_m": AXIS_DEPTH + SAND_BELOW_AXIS,
        "start_frame": {"x": 0.0, "y": 0.0, "z": AXIS_DEPTH, "heading_deg": math.degrees(HEADING)},
        "sections": sections, "defects": defects, "distractors": distractors})
    return folder


def _defect(name, label, subtype, s, theta, length, width, area, shape):
    return {"id": name, "class": label, "subtype": subtype, "asset_id": f"asset_{name}",
            "seed": sum(map(ord, name)), "section_id": int(s / SECTION_LENGTH), "s_m": s,
            "theta_deg": theta, "orientation_deg": 0.0, "length_mm": length, "width_max_mm": width,
            "width_mean_mm": width, "area_mm2": area, "shape": shape}


def write_rig(folder, width=240, height=160):
    """Small camera and two lamps in the files of the vehicle rig."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    camera = common.Camera(width, height, 90.0, (0.3, 0.0, 0.0),
                           geometry.optical_rpy(math.radians(35.0)), 0.05, 200.0)
    common.write_csv(folder / "camera.csv", common.CAMERA_COLUMNS, [camera.row()])
    lamps = [["lamp_left", 0.235, -0.36, -0.04, 0, 0.98, 0.3, 0.03, 70, 3000, 5600],
             ["lamp_right", 0.235, 0.36, -0.04, 0, 0.98, -0.3, 0.03, 70, 3000, 5600]]
    header = ("name", "x", "y", "z", "roll", "pitch", "yaw", "radius_m", "cone_deg", "lumens",
              "color_temperature_k")
    common.write_csv(folder / "lamps_boom.csv", header, lamps)
    common.write_csv(folder / "lamps_nose.csv", header, lamps)
    return camera


# ------------------------------------------------------------------------------------ ray tracer
def object_table(folder):
    """Object numbers of the stand-in: {number: entity name}, gaps as in the real simulator."""
    catalog = json.loads((Path(folder) / "catalog.json").read_text(encoding="utf-8"))
    names = [s["name"] for s in catalog["sections"]] + [d["id"] for d in catalog["distractors"]]
    names += [d["id"] for d in catalog["defects"]] + ["seabed_0000"]
    return {2 * k + 1: name for k, name in enumerate(names)}


def trace(camera, centre, rotation, scale=1):
    """Exact picture of the scene: z depth, distance, s, theta, object name index per sample."""
    width, height = camera.width * scale, camera.height * scale
    v, u = np.mgrid[0:height, 0:width]
    rays = camera.directions((u.ravel() + 0.5) / scale, (v.ravel() + 0.5) / scale)
    forward = rays[:, 2]
    rays = rays @ rotation.T
    start, tangent, up, right = axis_frame()
    offset = centre - start
    a = rays @ np.stack([up, right], 1)
    b = np.array([offset @ up, offset @ right])
    qa, qb, qc = (a ** 2).sum(1), a @ b, b @ b - RADIUS ** 2
    root = qb ** 2 - qa * qc
    with np.errstate(invalid="ignore", divide="ignore"):
        t_pipe = np.where(root >= 0, (-qb - np.sqrt(np.maximum(root, 0))) / qa, np.inf)
    s = offset @ tangent + t_pipe * (rays @ tangent)
    t_pipe = np.where((t_pipe > 0) & (s >= 0) & (s <= LENGTH), t_pipe, np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_sand = np.where(rays[:, 2] > 1e-9, (AXIS_DEPTH + SAND_BELOW_AXIS - centre[2]) / rays[:, 2], np.inf)
    distance = np.minimum(t_pipe, t_sand)
    on_pipe = t_pipe < t_sand
    hit = np.where(on_pipe, distance, 0.0)[:, None] * rays + centre
    theta = np.arctan2((hit - start) @ right, (hit - start) @ up)
    shape = (height, width)
    return {"distance": distance.reshape(shape), "z": (distance * forward).reshape(shape),
            "pipe": on_pipe.reshape(shape), "s": np.where(on_pipe, s, 0.0).reshape(shape),
            "theta": theta.reshape(shape)}


def object_ids(view, table):
    """Object numbers of a traced view from the exact shapes."""
    number = {name: k for k, name in table.items()}
    s, theta, pipe = view["s"], view["theta"], view["pipe"]
    ids = np.where(np.isfinite(view["distance"]), number["seabed_0000"], 0)
    section = np.clip((s / SECTION_LENGTH).astype(int), 0, int(LENGTH / SECTION_LENGTH) - 1)
    lookup = np.array([number[f"pipe_section_{k:04d}"] for k in range(int(LENGTH / SECTION_LENGTH))])
    ids = np.where(pipe, lookup[section], ids)
    for name, position in WELDS.items():
        ids[pipe & (np.abs(s - position) <= WELD_HALF)] = number[name]
    for name, position in JOINT.items():
        ids[pipe & (np.abs(s - position) <= JOINT_HALF)] = number[name]
    for name, (s0, theta0, islands) in {**STAINS, **CORROSION}.items():
        x, y = (s - s0) * 1000, (theta - math.radians(theta0)) * 1000 * RADIUS
        for cx, cy, a, b in islands:
            ids[pipe & (((x - cx) / a) ** 2 + ((y - cy) / b) ** 2 <= 1.0)] = number[name]
    for name, (s0, theta0, points, width) in CRACKS.items():
        near = pipe & (np.abs(s - s0) < 0.25)
        x, y = (s[near] - s0) * 1000, (theta[near] - math.radians(theta0)) * 1000 * RADIUS
        inside = np.zeros(len(x), dtype=bool)
        for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
            length = math.hypot(x1 - x0, y1 - y0)
            along = ((x - x0) * (x1 - x0) + (y - y0) * (y1 - y0)) / length
            across = ((x - x0) * (y1 - y0) - (y - y0) * (x1 - x0)) / length
            inside |= (along >= 0) & (along <= length) & (np.abs(across) <= 0.5 * width)
        ids[np.flatnonzero(near.ravel())[inside] // ids.shape[1],
            np.flatnonzero(near.ravel())[inside] % ids.shape[1]] = number[name]
    return ids.astype(np.uint16)


def shade(view, ids, table, attenuation, lumens, particles, seed):
    """Simple picture: albedo with texture, lamp light and blue daylight, attenuation and veil."""
    colour = np.zeros((*ids.shape, 3))
    s, theta = view["s"], view["theta"]
    grain = np.sin(70 * s + 3 * np.sin(9 * theta)) * np.sin(31 * theta + 5 * np.sin(13 * s))
    for number, name in table.items():
        albedo = (0.03, 0.03, 0.03) if name.startswith("crack") else \
            (0.30, 0.13, 0.05) if name.startswith("corrosion") else \
            (0.16, 0.20, 0.12) if name.startswith("stain") else \
            (0.45, 0.42, 0.38) if name.startswith("seabed") else \
            (0.55, 0.50, 0.40) if name.startswith(("pipe_weld", "pipe_joint")) else (0.62, 0.52, 0.16)
        colour[ids == number] = albedo
    colour *= (1.0 + 0.18 * grain)[..., None]
    distance = np.where(np.isfinite(view["distance"]), view["distance"], 1e3)[..., None]
    c = np.asarray(attenuation, dtype=float)
    lamp = lumens / 6000.0 / np.maximum(distance, 0.4) ** 2 * np.exp(-2.0 * c * distance)
    light = colour * (lamp + np.array([0.02, 0.12, 0.25]) * np.exp(-c * distance))
    veil = lumens / 6000.0 * np.array([0.02, 0.10, 0.09]) * (1.0 - np.exp(-c * distance)) * (c[1] > 0.1)
    picture = light + veil
    if particles:
        generator = np.random.default_rng(seed)
        rows, columns = (generator.integers(0, n, ids.size // 400) for n in ids.shape)
        picture[rows, columns] += 0.15
    return common.linear_to_srgb(picture * (0.35 / max(float(np.median(picture)), 1e-6)) * 0.6)


def capture(argv):
    """Stand-in for `auv_sim_tool capture`."""
    options, flags, k = {}, set(), 0
    while k < len(argv):
        name = argv[k].lstrip("-")
        if name.startswith("no-"):
            flags.add(name)
            k += 1
        else:
            options[name] = argv[k + 1]
            k += 2
    folder, out = os.environ["FAKE_SCENE_DIR"], Path(options["out"])
    camera = common.Camera.read(options["camera"])
    conditions = {r["name"]: r for r in common.read_csv(options["conditions"])}
    lamps = common.read_csv(options["lamps"], ("name", "lumens"))
    if len(lamps) != 2:
        raise SystemExit("two lamps expected")
    table = object_table(folder)
    rgb_scale, label_scale = int(options["rgb-scale"]), int(options["label-scale"])
    from auvsim.environment import attenuation
    log = []
    for number, job in enumerate(common.read_csv(options["jobs"])):
        pose = [float(job[k]) for k in common.POSE_COLUMNS]
        centre, rotation = camera.world_pose(pose[:3], pose[3:])
        if "no-labels" not in flags:
            view = trace(camera, centre, rotation, label_scale)
            common.write_png(out / "labels" / f"{job['sample_id']}.png",
                             common.encode_ids(object_ids(view, table)))
            depth = trace(camera, centre, rotation, 1)["z"]
            common.write_png(out / "depth" / f"{job['sample_id']}.png",
                             common.encode_depth(np.where(depth <= 20.0, depth, 0.0)))
        view = trace(camera, centre, rotation, rgb_scale)
        ids = object_ids(view, table)
        for name in job["conditions"].split("|"):
            row = conditions[name]
            picture = shade(view, ids, table, attenuation(float(row["jerlov"])),
                            sum(float(lamp["lumens"]) for lamp in lamps), float(row["particles"]) > 0, number)
            common.write_png(out / name / f"{job['sample_id']}.png", picture, level=1)
            log.append([job["sample_id"], name, 2, 1, 0.0, float(picture.mean()), 1e-4, *pose, *centre,
                        *rotation.ravel()])
    header = ["sample_id", "condition", "frames", "converged", "frame_difference", "mean_luminance",
              "exposure_used", *common.POSE_COLUMNS, "cam_x", "cam_y", "cam_z",
              *(f"cam_r{i}{j}" for i in range(3) for j in range(3))]
    common.write_csv(out / "capture_log.csv", header, log)
    common.write_csv(out / "objects.csv", ("object_id", "entity_name"), sorted(table.items()))
    return 0


class FixtureTest(unittest.TestCase):
    """The stand-in agrees with the camera model of the tools."""

    def test_traced_points_project_to_their_pixels(self):
        camera = common.Camera(120, 80, 90.0, (0.3, 0.0, 0.0), geometry.optical_rpy(0.6), 0.05, 200.0)
        point, _ = surface(np.array(4.5), np.array(0.3))
        centre, rotation = camera.world_pose(point - np.array([1.0, 0.5, 0.8]), (0.02, -0.03, 0.46))
        view = trace(camera, centre, rotation)
        rows, columns = np.nonzero(view["pipe"])
        points, _ = surface(view["s"][rows, columns], view["theta"][rows, columns])
        u, v, z = camera.project(points, centre, rotation)
        self.assertGreater(len(rows), 200)
        np.testing.assert_allclose(u, columns + 0.5, atol=1e-6)
        np.testing.assert_allclose(v, rows + 0.5, atol=1e-6)
        np.testing.assert_allclose(z, view["z"][rows, columns], atol=1e-9)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "capture":
        sys.exit(capture(sys.argv[2:]))
    unittest.main()
