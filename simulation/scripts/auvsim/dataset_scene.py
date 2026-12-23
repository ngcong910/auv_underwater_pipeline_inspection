"""Geometry of a generated pipeline scene, as far as the dataset tools need it.

Everything comes from the files of the pipeline generator (``catalog.json``, ``centerline.csv``,
``fragment.xml`` and the meshes), so the survey planner and the label check work on exactly the
shapes the simulator draws.
"""

import math
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import geometry, paths
from .dataset_common import DEFECT_CLASSES, DatasetError, read_json

SEABED_PREFIX = "seabed"
OBSTACLE_PREFIXES = ("rock_", "plant_")
LARGE_TRIANGLE_M = 12.0       # triangles longer than this are tested one by one


# ------------------------------------------------------------------------------------ meshes
def read_triangles(path):
    """Corner positions (N x 3 x 3) of a triangulated OBJ file."""
    vertices, faces = [], []
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("v "):
                vertices.append(line[2:])
            elif line.startswith("f "):
                faces.append(line[2:])
    points = np.array(" ".join(vertices).split(), dtype=float).reshape(-1, 3)
    corners = [token.split("/", 1)[0] for token in " ".join(faces).split()]
    if len(corners) != 3 * len(faces):
        raise DatasetError(f"{path}: only triangles are supported")
    return points[np.array(corners, dtype=np.int64).reshape(-1, 3) - 1]


def _numbers(node, name, count=3):
    text = node.get(name) if node is not None else None
    values = [float(x) for x in text.split()] if text else [0.0] * count
    if len(values) != count:
        raise DatasetError(f"attribute {name}=\"{text}\" needs {count} numbers")
    return values


@dataclass
class Entity:
    """A static object of the scenario."""

    name: str
    kind: str                       # type attribute: model, plane, box, ...
    mesh: Path = None
    scale: float = 1.0
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    translation: np.ndarray = field(default_factory=lambda: np.zeros(3))
    half_size: float = 0.0          # bounding radius of a primitive body
    _triangles: np.ndarray = None

    def triangles(self):
        """Corner positions in the world frame, N x 3 x 3 (empty for primitive bodies)."""
        if self.mesh is None:
            return np.zeros((0, 3, 3))
        if self._triangles is None:
            local = read_triangles(self.mesh) * self.scale
            self._triangles = local @ self.rotation.T + self.translation
        return self._triangles

    def bounds(self):
        """Lower and upper corner of the axis-aligned box in the world frame."""
        if self.mesh is None:
            return self.translation - self.half_size, self.translation + self.half_size
        corners = self.triangles().reshape(-1, 3)
        return corners.min(0), corners.max(0)


def read_entities(root, data_root):
    """All <static> elements below an XML element, as a dictionary by name."""
    out = {}
    for node in root.iter("static"):
        name, kind = node.get("name", ""), node.get("type", "")
        world = node.find("world_transform")
        rotation = geometry.rpy_to_matrix(*_numbers(world, "rpy"))
        translation = np.array(_numbers(world, "xyz"))
        entity = Entity(name, kind, rotation=rotation, translation=translation)
        part = node.find("visual")
        part = node.find("physical") if part is None else part
        mesh = part.find("mesh") if part is not None else None
        if kind == "model" and mesh is not None:
            origin = part.find("origin")
            entity.mesh = Path(data_root) / mesh.get("filename")
            entity.scale = float(mesh.get("scale", "1.0"))
            entity.rotation = rotation @ geometry.rpy_to_matrix(*_numbers(origin, "rpy"))
            entity.translation = rotation @ np.array(_numbers(origin, "xyz")) + translation
        elif kind in ("box", "sphere", "cylinder"):
            size = node.find("dimensions")
            if kind == "box":
                entity.half_size = 0.5 * math.dist((0, 0, 0), _numbers(size, "xyz"))
            else:
                entity.half_size = math.hypot(float(size.get("radius")),
                                              0.5 * float(size.get("height", "0")))
        out[name] = entity
    return out


def segment_distances(points, starts, edges):
    """Squared distance of N points to M line segments and the nearest position 0..1 on them."""
    origin = starts.mean(0)
    p, a = points - origin, starts - origin          # small numbers keep the difference exact
    size2 = np.maximum((edges ** 2).sum(1), 1e-18)
    along = p @ edges.T - (a * edges).sum(1)
    w = np.clip(along / size2, 0.0, 1.0)
    distance2 = (p ** 2).sum(1)[:, None] - 2.0 * (p @ a.T) + (a ** 2).sum(1)
    return np.maximum(distance2 - 2.0 * w * along + w * w * size2, 0.0), w


# ------------------------------------------------------------------------------------ seabed
class HeightField:
    """Depth z of a triangulated surface that is a function of x and y (NED, z down)."""

    def __init__(self, triangles, planes=(), cell=1.0):
        self.cell = cell
        self.planes = [float(z) for z in planes]
        tri = np.asarray(triangles, dtype=float).reshape(-1, 3, 3)
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        tri, det = tri[np.abs(det) > 1e-12], det[np.abs(det) > 1e-12]
        self._tri, self._det = tri, det
        if not len(tri):
            self._keys = np.zeros(0, dtype=np.int64)
            self._large = np.zeros(0, dtype=np.int64)
            return
        low, high = tri[:, :, :2].min(1), tri[:, :, :2].max(1)
        large = (high - low).max(1) > LARGE_TRIANGLE_M
        self._large = np.flatnonzero(large)
        small = np.flatnonzero(~large)
        first = np.floor(low[small] / cell).astype(np.int64)
        count = np.floor(high[small] / cell).astype(np.int64) - first + 1
        self._origin = first.min(0) if len(small) else np.zeros(2, dtype=np.int64)
        self._stride = int((first + count).max(0)[1] - self._origin[1] + 2) if len(small) else 1
        total = count.prod(1)
        owner = np.repeat(np.arange(len(small)), total)
        step = np.arange(total.sum()) - np.repeat(np.cumsum(total) - total, total)
        ix = first[owner, 0] + step // count[owner, 1] - self._origin[0]
        iy = first[owner, 1] + step % count[owner, 1] - self._origin[1]
        keys = ix * self._stride + iy
        order = np.argsort(keys, kind="stable")
        self._keys, self._members = keys[order], small[owner[order]]

    def _update(self, best, points, query, member):
        a = self._tri[member, 0]
        ab, ac = self._tri[member, 1] - a, self._tri[member, 2] - a
        ap = points[query] - a[:, :2]
        v = (ap[:, 0] * ac[:, 1] - ac[:, 0] * ap[:, 1]) / self._det[member]
        w = (ab[:, 0] * ap[:, 1] - ap[:, 0] * ab[:, 1]) / self._det[member]
        inside = (v >= -1e-9) & (w >= -1e-9) & (v + w <= 1.0 + 1e-9)
        z = a[:, 2] + v * ab[:, 2] + w * ac[:, 2]
        np.minimum.at(best, query[inside], z[inside])

    def depth(self, x, y):
        """Depth of the surface at (x, y); the highest layer wins, inf where nothing is."""
        points = np.stack(np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float)), -1)
        shape, points = points.shape[:-1], points.reshape(-1, 2)
        best = np.full(len(points), min(self.planes, default=math.inf))
        mesh = np.full(len(points), math.inf)
        if len(self._keys):
            grid = np.floor(points / self.cell).astype(np.int64) - self._origin
            valid = (grid >= 0).all(1) & (grid[:, 1] < self._stride)
            keys = np.where(valid, grid[:, 0] * self._stride + grid[:, 1], -1)
            begin = np.searchsorted(self._keys, keys, side="left")
            count = np.searchsorted(self._keys, keys, side="right") - begin
            query = np.repeat(np.arange(len(points)), count)
            step = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
            self._update(mesh, points, query, self._members[begin[query] + step])
        for member in self._large:
            everything = np.arange(len(points))
            self._update(mesh, points, everything, np.full(len(points), member))
        # the skirt or plane below the tiles only counts where there is no tile
        return np.where(np.isfinite(mesh), mesh, best).reshape(shape)


# ------------------------------------------------------------------------------------ defects
@dataclass
class Defect:
    """A crack or corrosion instance from the catalogue."""

    name: str
    label: str
    subtype: str
    asset_id: str
    seed: int
    section: int
    s: float                     # m along the pipe
    theta: float                 # rad, 0 = top, positive = right side
    length_mm: float
    width_mean_mm: float
    width_max_mm: float
    area_mm2: float
    entry: dict

    def paths(self):
        """Polylines of the vector shape, each an N x 2 array of (s [m], theta [rad])."""
        out = []
        for path in _vector_paths(self.entry):
            points = np.asarray(path, dtype=float).reshape(-1, 2).copy()
            points[:, 1] = np.radians(points[:, 1])
            out.append(points)
        return out


def _vector_paths(entry):
    """Point lists (s [m], theta [deg]) of the shape of a catalogue entry."""
    shape = entry.get("shape", {})
    if not isinstance(shape, dict):
        return []
    for key in ("polylines", "paths", "outlines", "polygons"):
        if key in shape:
            return [p["points"] if isinstance(p, dict) else p for p in shape[key]]
    return []


# ------------------------------------------------------------------------------------ scene
class Scene:
    """One generated pipeline."""

    def __init__(self, folder, data_root=None):
        self.folder = Path(folder)
        self.data_root = Path(data_root) if data_root else paths.simulation_root()
        for name in ("catalog.json", "centerline.csv", "fragment.xml"):
            if not (self.folder / name).is_file():
                raise DatasetError(f"{self.folder / name} does not exist; generate the pipeline first "
                                   "(simulation/scripts/generate_pipeline.py)")
        self.catalog = read_json(self.folder / "catalog.json")
        self.name = self.catalog["name"]
        self.radius = 0.5 * float(self.catalog["diameter_m"])
        self._read_centerline()
        self.entities = read_entities(ElementTree.parse(self.folder / "fragment.xml").getroot(),
                                      self.data_root)
        self.sections = [section_record(item) for item in self.catalog["sections"]]
        self.defects = {d.name: d for d in map(defect_record, self.catalog["defects"])}
        self.distractors = [distractor_record(item) for item in self.catalog.get("distractors", [])]
        self._seabed = None
        self._defect_faces = {}
        self._entity_section = {}

    # -------------------------------------------------------------------------------- centreline
    def _read_centerline(self):
        from .centerline import read_centerline
        line = read_centerline(self.folder / "centerline.csv")
        self.s, self.centre = line["s"], line["c"]
        self.tangent, self.up = line["t"], line["u"]
        self.length = float(self.s[-1])
        if (np.diff(self.s) <= 0.0).any():
            raise DatasetError(f"{self.folder / 'centerline.csv'}: s must increase")

    def frame(self, s):
        """Centre, tangent, up and right vectors (N x 3 each) at arc length s."""
        s = np.atleast_1d(np.asarray(s, dtype=float))
        i = np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.s) - 2)
        w = ((s - self.s[i]) / (self.s[i + 1] - self.s[i]))[:, None]
        centre = self.centre[i] + w * (self.centre[i + 1] - self.centre[i])
        tangent = self.tangent[i] + w * (self.tangent[i + 1] - self.tangent[i])
        up = self.up[i] + w * (self.up[i + 1] - self.up[i])
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        up -= (up * tangent).sum(1, keepdims=True) * tangent
        up /= np.linalg.norm(up, axis=1, keepdims=True)
        return centre, tangent, up, np.cross(tangent, up)

    def surface(self, s, theta, offset=0.0):
        """Points of the pipe surface and their outward normals for pairs (s, theta)."""
        s, theta = np.broadcast_arrays(np.atleast_1d(np.asarray(s, float)),
                                       np.atleast_1d(np.asarray(theta, float)))
        centre, _, up, right = self.frame(s)
        normal = np.cos(theta)[:, None] * up + np.sin(theta)[:, None] * right
        return centre + (self.radius + offset) * normal, normal

    def locate(self, points):
        """Nearest arc length, angle theta and distance from the axis of N x 3 points."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        out = np.empty((len(points), 3))
        for k in range(0, len(points), 2048):
            p = points[k:k + 2048]
            first, last = self._near_rows(p)
            a, edge = self.centre[first:last], np.diff(self.centre[first:last + 1], axis=0)
            distance2, w = segment_distances(p, a, edge)
            i = distance2.argmin(1)
            w = w[np.arange(len(p)), i]
            s = self.s[first + i] + w * (self.s[first + i + 1] - self.s[first + i])
            _, _, up, right = self.frame(s)
            radial = p - (a[i] + w[:, None] * edge[i])
            out[k:k + 2048] = np.stack([s, np.arctan2((radial * right).sum(1), (radial * up).sum(1)),
                                        np.linalg.norm(radial, axis=1)], 1)
        return out[:, 0], out[:, 1], out[:, 2]

    def _near_rows(self, points):
        """First and last+1 centreline row that can hold the nearest point of any given point."""
        middle = points.mean(0)
        spread = float(np.linalg.norm(points - middle, axis=1).max())
        distance = np.linalg.norm(self.centre - middle, axis=1)
        step = float(np.diff(self.s).max())
        rows = np.flatnonzero(distance <= distance.min() + 2.0 * spread + 2.0 * step)
        return max(int(rows[0]) - 1, 0), min(int(rows[-1]) + 1, len(self.s) - 1)

    # -------------------------------------------------------------------------------- surroundings
    @property
    def seabed(self):
        """Height field of all seabed tiles; planes fill the area without tiles."""
        if self._seabed is None:
            tiles = [e for n, e in self.entities.items() if n.startswith(SEABED_PREFIX)]
            meshes = [e.triangles() for e in tiles if e.mesh is not None]
            planes = [e.translation[2] for e in tiles if e.kind == "plane"]
            if not meshes and not planes:
                raise DatasetError(f"{self.folder / 'fragment.xml'} contains no seabed")
            self._seabed = HeightField(np.concatenate(meshes) if meshes else np.zeros((0, 3, 3)),
                                       planes)
        return self._seabed

    def obstacles(self):
        """Boxes (lower, upper corners, M x 3 each) of rocks and plants."""
        boxes = [e.bounds() for n, e in self.entities.items() if n.startswith(OBSTACLE_PREFIXES)]
        if not boxes:
            return np.zeros((0, 3)), np.zeros((0, 3))
        return np.array([b[0] for b in boxes]), np.array([b[1] for b in boxes])

    def section_at(self, s):
        """Index of the section that contains arc length s."""
        starts = np.array([section["s0"] for section in self.sections])
        return int(np.clip(np.searchsorted(starts, s, side="right") - 1, 0, len(starts) - 1))

    def section_of(self, name):
        """Section number of any pipeline entity (section, patch, weld, joint, stain, defect)."""
        if name.startswith(("pipe_section_", "pipe_elbow_")):
            return int(name.rsplit("_", 1)[1])
        if name in self.defects:
            return self.defects[name].section
        if name not in self._entity_section:
            entity = self.entities.get(name)
            if entity is None or entity.mesh is None:
                raise DatasetError(f"{name} was rendered but is not in {self.folder / 'fragment.xml'}")
            middle = entity.triangles().reshape(-1, 3).mean(0)
            self._entity_section[name] = self.section_at(float(self.locate(middle[None])[0][0]))
        return self._entity_section[name]

    def defect_faces(self, name):
        """Label mesh of a defect: triangle corners, centroids, unit normals and areas (m^2)."""
        if name not in self._defect_faces:
            if name not in self.entities:
                raise DatasetError(f"{name} is in the catalogue but not in fragment.xml")
            tri = self.entities[name].triangles()
            cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            area = 0.5 * np.linalg.norm(cross, axis=1)
            keep = area > 0.0
            tri, cross, area = tri[keep], cross[keep], area[keep]
            self._defect_faces[name] = (tri, tri.mean(1), cross / (2.0 * area[:, None]), area)
        return self._defect_faces[name]


def open_scene(scenario, assets=None, data_root=None):
    """Scene of a scenario of scenarios.yaml, or of an explicit folder with generated files."""
    if assets:
        return Scene(assets, data_root)
    from . import compose
    known = compose.scenario_list(data_root)
    if scenario not in known:
        raise DatasetError(f"unknown scenario '{scenario}', use {', '.join(known)}")
    folder = Path(compose.PIPELINE_FOLDER) / known[scenario]["pipeline"]
    return Scene(paths.data_path(folder, data_root), data_root)


def section_record(item):
    """Normalised section entry: index, name, kind, s0, s1 and the original entry."""
    index = int(item.get("index", item.get("id", item.get("section_id"))))
    kind = item.get("kind", "straight")
    s0, s1 = float(item.get("s0_m", item.get("s0", 0.0))), float(item.get("s1_m", item.get("s1", 0.0)))
    name = item.get("name", f"pipe_{'elbow' if kind == 'elbow' else 'section'}_{index:04d}")
    return {"index": index, "name": name, "kind": kind, "s0": s0, "s1": s1, "entry": item}


def defect_record(item):
    """Defect from a catalogue entry."""
    label = item["class"]
    if label not in DEFECT_CLASSES:
        raise DatasetError(f"unknown defect class {label}")
    return Defect(name=str(item["id"]), label=label, subtype=item["subtype"],
                  asset_id=str(item["asset_id"]), seed=int(item["seed"]), section=int(item["section_id"]),
                  s=float(item["s_m"]), theta=math.radians(float(item["theta_deg"])),
                  length_mm=float(item["length_mm"]), width_mean_mm=float(item["width_mean_mm"]),
                  width_max_mm=float(item["width_max_mm"]), area_mm2=float(item["area_mm2"]), entry=item)


def distractor_record(item):
    """Normalised distractor: id, kind (weld, joint, stain), s, theta."""
    name = str(item["id"])
    return {"id": name, "kind": item.get("kind", item.get("type", name.split("_")[0])),
            "s": float(item["s_m"]), "theta": math.radians(float(item.get("theta_deg", 0.0))),
            "section": item.get("section_id"), "entry": item}


# ------------------------------------------------------------------------------------ projection
def projected_faces(faces, camera, centre, rotation):
    """Size of a defect in the picture as if nothing stood in front of it.

    `faces` comes from `Scene.defect_faces`.  Returns a dictionary: `area` = projected area of the
    triangles that face the camera (px^2), `inside` = the part of it inside the picture,
    `facing` = share of the physical area that faces the camera, `centroid` = image position of the
    part inside the picture (None if there is none).
    """
    tri, middle, normal, area = faces
    to_camera = centre - middle
    front = ((normal * to_camera).sum(1) > 0.0) & \
        (((middle - centre) @ rotation[:, 2]) > camera.near)
    out = {"area": 0.0, "inside": 0.0, "facing": float(area[front].sum() / area.sum()) if len(area) else 0.0,
           "centroid": None}
    if not front.any():
        return out
    u, v, z = camera.project(tri[front].reshape(-1, 3), centre, rotation)
    keep = (z.reshape(-1, 3) > camera.near).all(1)
    u, v = u.reshape(-1, 3)[keep], v.reshape(-1, 3)[keep]
    size = 0.5 * np.abs((u[:, 1] - u[:, 0]) * (v[:, 2] - v[:, 0])
                        - (u[:, 2] - u[:, 0]) * (v[:, 1] - v[:, 0]))
    mu, mv = u.mean(1), v.mean(1)
    seen = (mu >= 0) & (mu < camera.width) & (mv >= 0) & (mv < camera.height)
    out["area"], out["inside"] = float(size.sum()), float(size[seen].sum())
    if out["inside"] > 0.0:
        out["centroid"] = (float((mu[seen] * size[seen]).sum() / out["inside"]),
                           float((mv[seen] * size[seen]).sum() / out["inside"]))
    return out
