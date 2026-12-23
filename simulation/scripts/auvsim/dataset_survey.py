"""Pose plans for the paired dataset: automatic survey, waypoint files and recorded pose logs.

The automatic survey places the vehicle, it does not steer it.  Every pose is one an AUV could
really hold: nearly level, any heading, clear of the pipe, the seabed and other objects.  The mix
of views is controlled here, because a plain fly-over would show mostly undamaged pipe.
"""

import math
from collections import Counter
from dataclasses import asdict, dataclass, field

import numpy as np

from . import geometry
from .dataset_common import (POSE_COLUMNS, VELOCITY_COLUMNS, DatasetError, check_sample_id,
                             read_csv, rounded)
from .dataset_scene import projected_faces, segment_distances
from .dataset_splits import MIN_SECTION_FRACTION

HULL_HALF_SIZE = (0.30, 0.25, 0.105)     # m, drawn shell 0.598 x 0.496 x 0.208 m
HARD_KINDS = ("weld", "joint", "stain", "buried", "border", "absent")
DISTANCES = ("near", "middle", "far")    # thirds of the distance range on a logarithmic scale
# Wanted mix of views.  Near views are more frequent, because most cracks are thinner than a pixel
# and nothing of them is left at the far end of the range; the other properties are balanced.
SHARES = {"pass": {"top": 1 / 3, "left": 1 / 3, "right": 1 / 3}, "direction": {1: 0.5, -1: 0.5},
          "distance": {"near": 0.45, "middle": 0.35, "far": 0.20}, "incidence": {0: 0.5, 1: 0.5}}
FORMAT_VERSION = 1


@dataclass
class Settings:
    """What the automatic survey should look like."""

    samples: int = 400
    seed: int = 1
    share_defect: float = 0.60
    share_normal: float = 0.25               # the rest are hard negatives
    views_per_defect: int = 2
    distance_m: tuple = (0.7, 2.5)           # lens to the target point on the pipe
    closeup_m: tuple = (0.7, 0.9)
    first_view_m: float = 1.15               # a small defect gets one view at most this far away
    max_incidence_deg: float = 60.0          # angle between view ray and surface normal
    max_tilt_deg: float = 4.0                # roll and pitch
    lens_clearance_m: float = 0.4
    body_clearance_m: float = 0.15
    view_range_m: float = 25.0               # farther objects are not drawn by the capture tool
    border_fraction: tuple = (0.003, 0.12)   # share of the picture for "pipe at the border"

    def with_distance(self, near, far):
        """Use another distance range; also limits the close-up and first-view distances."""
        if not self.lens_clearance_m < near < far:
            raise DatasetError(f"--distance needs {self.lens_clearance_m} < NEAR < FAR")
        self.distance_m = (near, far)
        self.closeup_m = (near, min(1.3 * near, far))
        self.first_view_m = min(self.first_view_m, far)
        return self

    def counts(self):
        """Number of defect, normal and hard-negative poses."""
        defect = int(round(self.samples * self.share_defect))
        normal = min(int(round(self.samples * self.share_normal)), self.samples - defect)
        return defect, normal, self.samples - defect - normal


@dataclass
class Content:
    """Predicted content of a view (pixels are estimates, the label pass is the truth)."""

    pipe_pixels: float
    sections: dict
    defects: dict
    distractors: list


@dataclass
class View:
    """One accepted pose."""

    centre: np.ndarray
    rpy: tuple
    category: str
    target: str
    distance: float
    incidence: float
    content: Content
    block: object = None
    extra: dict = field(default_factory=dict)


# ------------------------------------------------------------------------------------ planner
class Planner:
    """Chooses camera poses for one scene."""

    THETA_STEP = math.radians(15.0)
    S_STEP = 0.1

    def __init__(self, scene, camera, settings, blocks, lamp_points=()):
        self.scene, self.camera, self.settings = scene, camera, settings
        self.blocks = blocks
        self.random = np.random.default_rng(settings.seed)
        self.views = []
        self.usage = Counter()
        self.unreachable = []
        self._mount = geometry.rpy_to_matrix(*camera.rpy)
        half = np.array(HULL_HALF_SIZE)
        corners = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)
                            if (x, y, z) != (0, 0, 0)]) * half
        self._body_points = np.vstack([corners, np.reshape(np.asarray(lamp_points, float), (-1, 3))])
        self._box_low, self._box_high = scene.obstacles()
        self._sample_pipe()
        self._sample_distractors()

    # -------------------------------------------------------------------------------- tables
    def _sample_pipe(self):
        """Exposed points of the whole pipe surface with their normal, section and size."""
        scene = self.scene
        theta = np.arange(-math.pi + 0.5 * self.THETA_STEP, math.pi, self.THETA_STEP)
        count = max(2, int(round(scene.length / self.S_STEP)))
        s = (np.arange(count) + 0.5) * scene.length / count
        grid_s, grid_theta = (a.ravel() for a in np.meshgrid(s, theta, indexing="ij"))
        points, normals = scene.surface(grid_s, grid_theta)
        exposed = points[:, 2] < scene.seabed.depth(points[:, 0], points[:, 1]) - 0.002
        self.line_s = s
        self.buried = 1.0 - exposed.reshape(len(s), -1).mean(1)
        starts = np.array([section["s0"] for section in scene.sections])
        section = np.clip(np.searchsorted(starts, grid_s, side="right") - 1, 0, len(starts) - 1)
        self._pipe = (points[exposed], normals[exposed], section[exposed])
        self._patch_area = scene.length / count * self.THETA_STEP * scene.radius
        self._ring_centre = scene.frame(s)[0]
        ring = np.flatnonzero(exposed) // len(theta)
        self._ring_start = np.searchsorted(ring, np.arange(count + 1))
        self._defect_places = {name: scene.surface(d.s, d.theta)[0][0]
                               for name, d in scene.defects.items()}

    def _sample_distractors(self):
        """Test points of every weld, joint and stain."""
        self._distractor_points = []
        for item in self.scene.distractors:
            angles = [item["theta"]] if item["kind"] == "stain" else np.radians([-75, -40, 0, 40, 75])
            self._distractor_points.append(self.scene.surface(np.full(len(angles), item["s"]), angles))

    # -------------------------------------------------------------------------------- geometry
    def _rotations(self, rpy):
        """Body-to-world and camera-to-world rotations of N attitudes."""
        roll, pitch, yaw = np.asarray(rpy, dtype=float).T
        cr, sr, cp, sp, cy, sy = (np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch),
                                  np.cos(yaw), np.sin(yaw))
        body = np.stack([
            np.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], -1),
            np.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], -1),
            np.stack([-sp, cp * sr, cp * cr], -1)], 1)
        return body, body @ self._mount

    def _image_position(self, points, centres, rotations):
        """Image coordinates of one point per camera."""
        local = np.einsum("nij,ni->nj", rotations, points - centres)
        z = np.maximum(local[:, 2], 1e-6)
        camera = self.camera
        return (0.5 * camera.width + camera.focal * local[:, 0] / z,
                0.5 * camera.height + camera.focal * local[:, 1] / z, local[:, 2])

    def _attitudes(self, count):
        limit = math.radians(self.settings.max_tilt_deg)
        return np.clip(self.random.normal(0.0, 0.45 * limit, (count, 2)), -limit, limit)

    def candidates(self, point, normal, count, distance, edge=0.10, yaw_spread=0.62):
        """Random poses that show `point` at least `edge` (share of the picture) inside the frame.

        Returns camera centres, attitudes, distances and incidence angles.
        """
        half_v = math.atan(0.5 * self.camera.height / self.camera.focal)
        tilt = math.asin(max(-1.0, min(1.0, self._mount[2, 2])))
        low, high = distance
        d = low * (high / low) ** self.random.random(count)
        roll_pitch = self._attitudes(count)
        reach = math.radians(self.settings.max_tilt_deg)
        steep = self.random.uniform(max(tilt - half_v - reach, math.radians(1.0)),
                                    min(tilt + half_v + reach, math.radians(89.0)), count)
        bearing = self.random.uniform(-math.pi, math.pi, count)
        ray = np.stack([np.cos(steep) * np.cos(bearing), np.cos(steep) * np.sin(bearing),
                        np.sin(steep)], 1)
        cosine = -(ray @ normal)
        yaw = bearing + self.random.uniform(-yaw_spread, yaw_spread, count)
        rpy = np.column_stack([roll_pitch, np.arctan2(np.sin(yaw), np.cos(yaw))])
        centres = point - d[:, None] * ray
        u, v, z = self._image_position(point[None], centres, self._rotations(rpy)[1])
        width, height = self.camera.width, self.camera.height
        good = (cosine >= math.cos(math.radians(self.settings.max_incidence_deg))) & (z > 0.0) & \
            (np.abs(u / width - 0.5) <= 0.5 - edge) & (np.abs(v / height - 0.5) <= 0.5 - edge)
        centres, rpy, d, cosine = centres[good], rpy[good], d[good], cosine[good]
        clear = self.clear(centres, rpy)
        return centres[clear], rpy[clear], d[clear], np.degrees(np.arccos(np.minimum(cosine[clear], 1.0)))

    def clear(self, centres, rpy):
        """True for poses whose lens and body keep their distance from everything."""
        if not len(centres):
            return np.zeros(0, dtype=bool)
        settings, scene = self.settings, self.scene
        angle = np.arange(0.0, 2.0 * math.pi, math.pi / 4.0)
        ring = [np.zeros((1, 2))] + [r * np.stack([np.cos(angle), np.sin(angle)], 1)
                                     for r in (0.15, 0.3, settings.lens_clearance_m)]
        ring = np.concatenate(ring)
        spots = centres[:, None, :2] + ring[None]
        rise = scene.seabed.depth(spots[..., 0], spots[..., 1]) - centres[:, None, 2]
        lens = ((rise > 0.0) & (np.hypot(np.hypot(*ring.T)[None], rise)
                                >= settings.lens_clearance_m)).all(1)
        lens &= centres[:, 2] > settings.lens_clearance_m
        lens &= self._pipe_gap(centres) >= settings.lens_clearance_m
        lens &= self._box_gap(centres) >= settings.lens_clearance_m
        index = np.flatnonzero(lens)
        if len(index):
            body, _ = self._rotations(rpy[index])
            origin = centres[index] - body @ np.asarray(self.camera.position)
            points = (origin[:, None, :] + np.einsum("nij,kj->nki", body, self._body_points))
            flat = points.reshape(-1, 3)
            gap = np.minimum(self._pipe_gap(flat), self._box_gap(flat))
            gap = np.minimum(gap, scene.seabed.depth(flat[:, 0], flat[:, 1]) - flat[:, 2])
            gap = np.minimum(gap, flat[:, 2])
            lens[index] = (gap.reshape(len(index), -1) >= settings.body_clearance_m).all(1)
        return lens

    def _pipe_gap(self, points):
        """Distance to the pipe surface, computed on the part of the line near the points."""
        scene = self.scene
        low, high = points.min(0) - 3.0, points.max(0) + 3.0
        near = np.flatnonzero(((scene.centre >= low) & (scene.centre <= high)).all(1))
        if not len(near):
            return np.full(len(points), 3.0)
        rows = np.arange(max(near[0] - 1, 0), min(near[-1] + 2, len(scene.centre)))
        a, edge = scene.centre[rows[:-1]], np.diff(scene.centre[rows], axis=0)
        return np.sqrt(segment_distances(points, a, edge)[0].min(1)) - scene.radius

    def _box_gap(self, points):
        if not len(self._box_low):
            return np.full(len(points), math.inf)
        middle = points.mean(0)
        reach = np.linalg.norm(points - middle, axis=1).max() + 2.0
        outside = np.maximum(np.maximum(self._box_low - middle, middle - self._box_high), 0.0)
        near = np.linalg.norm(outside, axis=1) < reach
        if not near.any():
            return np.full(len(points), 2.0)
        low, high = self._box_low[near], self._box_high[near]
        outside = np.maximum(np.maximum(low[None] - points[:, None], points[:, None] - high[None]), 0.0)
        return np.linalg.norm(outside, axis=2).min(1)

    # -------------------------------------------------------------------------------- content
    def content(self, centre, rpy):
        """Prediction of what the camera shows."""
        camera, reach = self.camera, self.settings.view_range_m
        rotation = self._rotations(np.asarray(rpy, dtype=float)[None])[1][0]
        points, normals, section = self._near_pipe(centre, reach)
        ray = points - centre
        distance = np.linalg.norm(ray, axis=1)
        facing = -(normals * ray).sum(1) / np.maximum(distance, 1e-9)
        u, v, z = camera.project(points, centre, rotation)
        seen = (facing > 0.0) & (distance < reach) & camera.inside(u, v, z)
        size = (camera.focal ** 2 * self._patch_area * facing[seen] * distance[seen]
                / np.maximum(z[seen], 0.05) ** 3)
        total = np.bincount(section[seen], weights=size) if seen.any() else np.zeros(0)
        sections = {int(k): float(total[k]) for k in np.flatnonzero(total)}
        defects = {}
        for name, place in self._defect_places.items():
            if np.linalg.norm(place - centre) > reach + 0.5:
                continue
            area = projected_faces(self.scene.defect_faces(name), camera, centre, rotation)["inside"]
            if area > 0.0:
                defects[name] = area
        distractors = []
        for item, (spots, normal) in zip(self.scene.distractors, self._distractor_points):
            if np.linalg.norm(spots[0] - centre) > 4.0:
                continue
            u, v, z = camera.project(spots, centre, rotation)
            if (camera.inside(u, v, z, 10.0) & (((centre - spots) * normal).sum(1) > 0.0)).any():
                distractors.append(item["id"])
        return Content(float(size.sum()), sections, defects, distractors)

    def _near_pipe(self, centre, reach):
        """Surface samples of the rings within `reach` of a point."""
        near = np.linalg.norm(self._ring_centre - centre, axis=1) < reach + self.scene.radius
        edge = np.flatnonzero(np.diff(np.concatenate([[False], near, [False]]).astype(np.int8)))
        parts = [slice(self._ring_start[a], self._ring_start[b]) for a, b in edge.reshape(-1, 2)]
        if not parts:
            return tuple(table[:0] for table in self._pipe)
        return tuple(np.concatenate([table[part] for part in parts]) for table in self._pipe)

    def visible_share(self, name, centre):
        """Share of the camera-facing part of a defect that the seabed or a rock does not hide."""
        _, middle, normal, _ = self.scene.defect_faces(name)
        middle = middle[(normal * (centre - middle)).sum(1) > 0.0]
        if not len(middle):
            return 0.0
        middle = middle[:: max(1, len(middle) // 24)]
        step = np.linspace(0.04, 0.96, 24)
        line = centre + (middle - centre)[:, None, :] * step[None, :, None]
        free = (line[..., 2] < self.scene.seabed.depth(line[..., 0], line[..., 1])).all(1)
        if len(self._box_low):
            gap = self._box_gap(line.reshape(-1, 3)).reshape(len(middle), -1)
            free &= (gap > 0.0).all(1)
        return float(free.mean())

    def block_for(self, s):
        """Block that contains arc length s, or None inside a guard section."""
        return next((b for b in self.blocks if b.s0 <= s <= b.s1), None)

    def stays_inside(self, content, block):
        """True when nothing of another block and no guard section is clearly visible."""
        limit = MIN_SECTION_FRACTION * self.camera.width * self.camera.height * 0.75
        if any(area >= limit and not block.contains(k) for k, area in content.sections.items()):
            return False
        return all(block.contains(self.scene.defects[name].section) for name in content.defects)

    # -------------------------------------------------------------------------------- choice
    def describe(self, centres, rpy, distances):
        """Per view: pass (top, left, right), travel direction, distance class, arc length."""
        centres, rpy = np.atleast_2d(centres), np.atleast_2d(np.asarray(rpy, dtype=float))
        s, _, _ = self.scene.locate(centres)
        axis, tangent, _, right = self.scene.frame(s)
        side = ((centres - axis) * right).sum(1)
        forward = np.cos(rpy[:, 2]) * tangent[:, 0] + np.sin(rpy[:, 2]) * tangent[:, 1]
        near, far = self.settings.distance_m
        band = 3.0 * np.log(np.maximum(distances, near) / near) / math.log(far / near)
        band = np.minimum(np.atleast_1d(band), 2.0).astype(int)
        return [("top" if abs(y) <= 0.4 else ("right" if y > 0.0 else "left"), 1 if f >= 0.0 else -1,
                 DISTANCES[b], float(p))
                for y, f, b, p in zip(side, forward, band, s)]

    @staticmethod
    def _kinds(labels, incidence):
        return (("pass", labels[0]), ("direction", labels[1]), ("distance", labels[2]),
                ("incidence", int(incidence >= 35.0)))

    def _cost(self, labels, incidence):
        """Lower for kinds of views that are rarer than SHARES asks for."""
        return sum(self.usage[key] / SHARES[key[0]][key[1]]
                   for key in self._kinds(labels, incidence))

    def _count(self, labels, incidence):
        self.usage.update(self._kinds(labels, incidence))

    def _duplicate(self, centre, rpy, distance=0.25, angle_deg=10.0):
        axis = self._rotations(np.asarray(rpy, dtype=float)[None])[1][0][:, 2]
        for view in self.views:
            if np.linalg.norm(view.centre - centre) < distance and \
                    float(view.extra["axis"] @ axis) > math.cos(math.radians(angle_deg)):
                return True
        return False

    def _accept(self, view):
        rotation = self._rotations(np.asarray(view.rpy, dtype=float)[None])[1][0]
        labels = self.describe(view.centre, view.rpy, view.distance)[0]
        view.extra.update(axis=rotation[:, 2], labels=labels)
        self._count(labels, view.incidence)
        self.views.append(view)
        return view

    def _ranked(self, found, limit):
        """Candidate indices, rare kinds of views first with some randomness."""
        centres, rpy, distance, incidence = found
        order = self.random.permutation(len(centres))[:4 * limit]
        if not len(order):
            return []
        noise = self.random.random(len(order)) * (2.0 + 0.02 * len(self.views))
        labels = self.describe(centres[order], rpy[order], distance[order])
        cost = [self._cost(label, incidence[i]) + e for label, i, e in zip(labels, order, noise)]
        return [int(order[k]) for k in np.argsort(cost, kind="stable")[:limit]]

    def look_at_defect(self, name, coverage, wanted):
        """Best new view of a defect, or None."""
        defect = self.scene.defects[name]
        block = self.block_for(defect.s)
        if block is None or not block.contains(defect.section):
            return None
        earlier = [v for v in self.views if name in v.content.defects and v.extra.get("aim") == name]
        size = projected_reach(defect)
        near, far = self.settings.distance_m
        near = max(near, min(1.2, 1.1 * size))
        if not earlier and size <= 0.5:
            far = max(self.settings.first_view_m, near + 0.2)
        best, best_score = None, -1.0
        for _ in range(3):
            jitter = 0.25 * size * self.random.uniform(-1.0, 1.0)
            point, normal = self.scene.surface(np.clip(defect.s + jitter * (defect.length_mm > 200.0),
                                                       0.0, self.scene.length), defect.theta)
            found = self.candidates(point[0], normal[0], 500, (near, far))
            for i in self._ranked(found, 10):
                centre, rpy = found[0][i], tuple(found[1][i])
                if self._duplicate(centre, rpy) or not self._new_viewpoint(centre, point[0], earlier):
                    continue
                content = self.content(centre, rpy)
                if name not in content.defects or not self.stays_inside(content, block):
                    continue
                rotation = self._rotations(np.asarray(rpy)[None])[1][0]
                size_px = projected_faces(self.scene.defect_faces(name), self.camera, centre, rotation)
                share = self.visible_share(name, centre)
                if size_px["inside"] < 0.6 * size_px["area"] or share < 0.6:
                    continue
                view = View(centre, rpy, "defect", name, float(found[2][i]), float(found[3][i]),
                            content, block, {"aim": name})
                gain = sum(1.0 for other in self._well_seen(view) if coverage[other] < wanted)
                if gain > best_score:
                    best_score, best = gain, view
            if best is not None:
                return best
        return best

    def _well_seen(self, view):
        """Defects that count as seen in a view: the target and others within the survey distance."""
        limit = self.settings.distance_m[1]
        return [name for name, area in view.content.defects.items() if name == view.target
                or (area >= 4.0 and np.linalg.norm(self._defect_places[name] - view.centre) <= limit)]

    @staticmethod
    def _new_viewpoint(centre, point, earlier, angle_deg=20.0, ratio=1.35):
        """True when the view differs in direction or distance from the earlier ones."""
        ray = centre - point
        for view in earlier:
            other = view.centre - point
            a, b = np.linalg.norm(ray), np.linalg.norm(other)
            if float(ray @ other) / (a * b) > math.cos(math.radians(angle_deg)) \
                    and max(a, b) / min(a, b) < ratio:
                return False
        return True

    def plan_defects(self, count):
        """Defect views: every defect gets its wanted number of viewpoints first."""
        names = [n for n, d in self.scene.defects.items()
                 if (self.block_for(d.s) or _NOWHERE).contains(d.section)]
        coverage = Counter()
        wanted = self.settings.views_per_defect
        blocked, made = Counter(), 0
        while made < count and names:
            open_names = [n for n in names if blocked[n] < 3]
            if not open_names:
                break
            level = min(coverage[n] for n in open_names)
            pool = [n for n in open_names if coverage[n] == level]
            name = pool[int(self.random.integers(len(pool)))]
            view = self.look_at_defect(name, coverage, max(wanted, level + 1))
            if view is None:
                blocked[name] += 1
                continue
            self._accept(view)
            made += 1
            coverage.update(self._well_seen(view))
        self.unreachable = sorted(n for n in names if coverage[n] == 0)
        self.coverage = {n: int(coverage[n]) for n in self.scene.defects}
        return made

    def _free_s(self, s):
        block = self.block_for(s)
        return block if block is not None and block.s0 + 0.3 <= s <= block.s1 - 0.3 else None

    def _search(self, count, make_target, category, distance, accept, edge=0.10, spread=0.62,
                tries=60):
        """Add up to `count` defect-free views; `make_target` returns (name, s, theta)."""
        made = failed = 0
        while made < count and failed < tries + 4 * count:
            name, s, theta = make_target()
            block = self._free_s(s)
            view = None
            if block is not None:
                point, normal = self.scene.surface(s, theta)
                found = self.candidates(point[0], normal[0], 400, distance, edge, spread)
                for i in self._ranked(found, 8):
                    centre, rpy = found[0][i], tuple(found[1][i])
                    if self._duplicate(centre, rpy):
                        continue
                    content = self.content(centre, rpy)
                    if content.defects or not self.stays_inside(content, block) \
                            or not accept(content, name):
                        continue
                    view = View(centre, rpy, category, name, float(found[2][i]), float(found[3][i]),
                                content, block)
                    break
            if view is None:
                failed += 1
                continue
            self._accept(view)
            made += 1
        return made

    def _any_spot(self):
        theta = math.radians(float(self.random.uniform(-100.0, 100.0)))
        return "pipe", float(self.random.uniform(0.3, self.scene.length - 0.3)), theta

    def _distractor_spot(self, kind=None):
        pool = [d for d in self.scene.distractors if kind in (None, d["kind"])]
        if not pool:
            return self._any_spot()
        item = pool[int(self.random.integers(len(pool)))]
        theta = item["theta"]
        if item["kind"] != "stain":
            theta = math.radians(float(self.random.uniform(-90.0, 90.0)))
        return item["id"], item["s"], theta

    def plan_normal(self, count):
        """Undamaged pipe with at least one weld, joint or stain in the picture."""
        return self._search(count, lambda: self._distractor_spot() if self.random.random() < 0.7
                            else self._any_spot(), "normal", self.settings.distance_m,
                            lambda content, _: bool(content.distractors))

    def _buried_spot(self):
        pool = np.flatnonzero(self.buried >= np.quantile(self.buried, 0.85))
        k = int(pool[int(self.random.integers(len(pool)))])
        edge = math.pi * (1.0 - self.buried[k])            # angle at which the sand touches the pipe
        side = 1.0 if self.random.random() < 0.5 else -1.0
        return "buried", float(self.line_s[k]), side * float(max(edge - math.radians(30.0), 0.3))

    def _look_away(self, count):
        """Views of the seabed next to the pipe without any pipe in the picture."""
        made = 0
        low, high = self.settings.distance_m
        for _ in range(200 + 100 * count):
            if made >= count:
                break
            _, s, _ = self._any_spot()
            block = self._free_s(s)
            if block is None:
                continue
            axis, _, _, right = self.scene.frame(s)
            side = float(self.random.uniform(1.2, 8.0)) * (1.0 if self.random.random() < 0.5 else -1.0)
            spot = axis[0] + side * right[0]
            roll_pitch = self._attitudes(1)[0]
            spot[2] = float(self.scene.seabed.depth(spot[0], spot[1])) - \
                float(self.random.uniform(0.75, 1.8))
            rpy = (float(roll_pitch[0]), float(roll_pitch[1]), float(self.random.uniform(-math.pi, math.pi)))
            if not self.clear(spot[None], np.array([rpy]))[0] or self._duplicate(spot, rpy):
                continue
            distance = self._ground_distance(spot, rpy)
            content = self.content(spot, rpy)
            if content.pipe_pixels > 0.0 or content.defects or not low <= distance <= high + 1.0:
                continue
            nearest = float(self.scene.locate(spot[None])[0][0])
            if self.block_for(nearest) is not block:
                continue
            self._accept(View(spot, rpy, "hard_negative", "absent", distance, 0.0, content, block))
            made += 1
        return made

    def _ground_distance(self, centre, rpy):
        """Distance from the lens to the seabed along the view axis."""
        axis = self._rotations(np.asarray(rpy, dtype=float)[None])[1][0][:, 2]
        t = np.linspace(0.1, 8.0, 160)
        line = centre + t[:, None] * axis
        hit = np.flatnonzero(line[:, 2] >= self.scene.seabed.depth(line[:, 0], line[:, 1]))
        return float(t[hit[0]]) if len(hit) else math.inf

    def plan_hard(self, count):
        """Hard negatives, the kinds of HARD_KINDS in equal numbers."""
        made = Counter()
        share = [count // len(HARD_KINDS) + (k < count % len(HARD_KINDS)) for k in range(len(HARD_KINDS))]
        area = self.camera.width * self.camera.height
        low, high = self.settings.border_fraction
        closeup, wide = self.settings.closeup_m, self.settings.distance_m
        for kind, number in zip(HARD_KINDS, share):
            before = len(self.views)
            if kind in ("weld", "joint", "stain"):
                made[kind] = self._search(number, lambda k=kind: self._distractor_spot(k), "hard_negative",
                                          closeup, lambda content, name: name in content.distractors)
            elif kind == "buried":
                made[kind] = self._search(number, self._buried_spot, "hard_negative",
                                          (wide[0], min(1.5, wide[1])), lambda content, _: True)
            elif kind == "border":
                made[kind] = self._search(
                    number, self._any_spot, "hard_negative", wide,
                    lambda content, _: low * area <= content.pipe_pixels <= high * area,
                    edge=0.0, spread=0.85, tries=300)
            else:
                made[kind] = self._look_away(number)
            for view in self.views[before:]:
                view.extra["hard_kind"] = kind
        return sum(made.values())

    def run(self):
        """Plan everything; returns the views in random order."""
        defect, normal, hard = self.settings.counts()
        made = {"defect": self.plan_defects(defect)}
        made["hard_negative"] = self.plan_hard(hard)
        made["normal"] = self.plan_normal(normal + (hard - made["hard_negative"]))
        missing = self.settings.samples - len(self.views)
        if missing > 0:                         # a short line can run out of defect-free views
            made["defect"] += self.plan_defects_again(missing)
        self.views = self._mixed(self.views)
        return self.views

    def _mixed(self, views):
        """Random order in which every first part of the list has about the same mix of kinds."""
        groups = {}
        for i in self.random.permutation(len(views)):
            view = views[i]
            groups.setdefault((view.category, view.extra.get("hard_kind")), []).append(view)
        keyed = [((rank + self.random.random()) / len(group), number, rank, view)
                 for number, group in enumerate(groups.values()) for rank, view in enumerate(group)]
        return [item[3] for item in sorted(keyed, key=lambda item: item[:3])]

    def plan_defects_again(self, count):
        """More defect views when another category could not be filled."""
        before = self.coverage
        made = self.plan_defects(count)
        self.coverage = {n: before.get(n, 0) + c for n, c in self.coverage.items()}
        self.unreachable = sorted(n for n in self.unreachable if self.coverage[n] == 0)
        return made


class _Nowhere:
    @staticmethod
    def contains(_):
        """A position in a guard section belongs to no block."""
        return False


_NOWHERE = _Nowhere()


def projected_reach(defect):
    """Largest extent of a defect in metres."""
    return max(defect.length_mm, defect.width_max_mm) * 1e-3


# ------------------------------------------------------------------------------------ plans
def survey_plan(scene, camera, settings, blocks, lamp_points=()):
    """Automatic survey as a plan dictionary (see README of the dataset)."""
    planner = Planner(scene, camera, settings, blocks, lamp_points)
    views = planner.run()
    if len(views) < settings.samples:
        raise DatasetError(f"only {len(views)} of {settings.samples} poses satisfy all rules; "
                           "ask for fewer samples or relax the limits")
    poses = []
    for number, view in enumerate(views, start=1):
        origin = camera.body_position(view.centre, view.rpy)
        pass_name, direction, _, _ = view.extra["labels"]
        poses.append({
            "sample_id": f"{number:06d}",
            "pose": rounded(dict(zip(POSE_COLUMNS, [*origin.tolist(), *view.rpy])), 6),
            "velocity": None, "stamp": None, "category": view.category, "target": view.target,
            "hard_kind": view.extra.get("hard_kind"), "pass": pass_name, "direction": direction,
            "block": view.block.index, "split": view.block.split,
            "distance_m": round(view.distance, 4), "incidence_deg": round(view.incidence, 2),
            "expected": {"pipeline_fraction": round(view.content.pipe_pixels
                                                    / (camera.width * camera.height), 4),
                         "defects": {k: round(v, 1) for k, v in sorted(view.content.defects.items())}}})
    statistics = {
        "category": dict(Counter(v.category for v in views)),
        "hard_kind": dict(Counter(v.extra["hard_kind"] for v in views if "hard_kind" in v.extra)),
        "pass": dict(Counter(v.extra["labels"][0] for v in views)),
        "direction": dict(Counter(str(v.extra["labels"][1]) for v in views)),
        "distance": dict(Counter(v.extra["labels"][2] for v in views)),
        "split": dict(Counter(v.block.split for v in views)),
        "views_per_defect": dict(sorted(planner.coverage.items())),
        "defects_without_view": planner.unreachable,
        "defects_in_guard_sections": sorted(
            n for n, d in scene.defects.items()
            if not (planner.block_for(d.s) or _NOWHERE).contains(d.section))}
    return plan_document("auto_survey", scene, camera, poses, blocks, asdict(settings), statistics)


def plan_document(kind, scene, camera, poses, blocks, settings, statistics):
    """Common part of all plans."""
    return {"format_version": FORMAT_VERSION, "kind": kind, "scene": scene.name,
            "scene_seed": scene.catalog.get("seed"),
            "generator_version": scene.catalog.get("generator_version"),
            "camera": camera.as_dict(), "settings": rounded(settings),
            "blocks": [rounded(b.as_dict(), 4) for b in blocks], "statistics": statistics,
            "poses": poses}


def _pose_values(row, where):
    """Pose from a CSV row; angles in rad, or in degrees when the column ends in _deg."""
    pose = {}
    for name in POSE_COLUMNS:
        text = row.get(name, "")
        factor = 1.0
        if text == "" and name in ("roll", "pitch", "yaw") and row.get(f"{name}_deg", "") != "":
            text, factor = row[f"{name}_deg"], math.pi / 180.0
        if text == "" and name in ("roll", "pitch"):
            text = "0"
        try:
            pose[name] = float(text) * factor
        except ValueError:
            raise DatasetError(f"{where}: '{text}' is not a number for {name}") from None
        if not math.isfinite(pose[name]):
            raise DatasetError(f"{where}: {name} is not finite")
    return pose


def read_waypoints(path, spacing=None):
    """Poses of a waypoint file (x, y, z, yaw or yaw_deg, optional roll and pitch).

    With `spacing` (m) poses are added on the straight lines between the waypoints; the attitude is
    interpolated along the shorter way.
    """
    rows = read_csv(path, ("x", "y", "z"))
    points = [_pose_values(row, f"{path} row {i}") for i, row in enumerate(rows, start=1)]
    if not points:
        raise DatasetError(f"{path} contains no waypoint")
    if spacing is None:
        return points
    if spacing <= 0.0:
        raise DatasetError("the spacing must be positive")
    out = []
    for a, b in zip(points[:-1], points[1:]):
        length = math.dist([a[k] for k in "xyz"], [b[k] for k in "xyz"])
        steps = max(1, int(round(length / spacing)))
        for k in range(steps):
            t = k / steps
            pose = {name: a[name] + t * (b[name] - a[name]) for name in "xyz"}
            for name in ("roll", "pitch", "yaw"):
                pose[name] = geometry.wrap_angle(a[name] + t * geometry.wrap_angle(b[name] - a[name]))
            out.append(pose)
    return out + [points[-1]]


def read_pose_log(path):
    """Rows of the ROS 2 dataset recorder: poses with body velocity, time stamp and sample id."""
    rows = read_csv(path, ("sample_id", *POSE_COLUMNS, *VELOCITY_COLUMNS, "stamp"))
    out = []
    for i, row in enumerate(rows, start=1):
        where = f"{path} row {i}"
        velocity = {}
        for name in VELOCITY_COLUMNS:
            try:
                velocity[name] = float(row[name])
            except ValueError:
                raise DatasetError(f"{where}: '{row[name]}' is not a number for {name}") from None
        try:
            stamp = float(row["stamp"]) if row["stamp"] != "" else None
        except ValueError:
            raise DatasetError(f"{where}: '{row['stamp']}' is not a time in seconds") from None
        out.append({"sample_id": check_sample_id(row["sample_id"]), "pose": _pose_values(row, where),
                    "velocity": velocity, "stamp": stamp})
    if len({item["sample_id"] for item in out}) != len(out):
        raise DatasetError(f"{path}: a sample_id is used twice")
    return out


def thin_out(poses, min_distance, min_angle_deg):
    """Indices of the poses that differ enough from every pose kept before."""
    kept, places = [], []
    for i, pose in enumerate(poses):
        position = np.array([pose[k] for k in "xyz"])
        axes = geometry.rpy_to_matrix(pose["roll"], pose["pitch"], pose["yaw"])
        for other, other_axes in places:
            turned = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (np.trace(axes @ other_axes.T) - 1)))))
            if np.linalg.norm(position - other) < min_distance and turned < min_angle_deg:
                break
        else:
            kept.append(i)
            places.append((position, axes))
    return kept


def replay_plan(kind, scene, camera, items, blocks, settings, lamp_points=(), check=True):
    """Plan from given poses.  Poses inside an object are refused when `check` is set."""
    planner = Planner(scene, camera, Settings(samples=len(items)), blocks, lamp_points)
    planner.settings.lens_clearance_m = settings.get("lens_clearance_m", 0.1)
    planner.settings.body_clearance_m = settings.get("body_clearance_m", 0.0)
    poses, refused = [], []
    for number, item in enumerate(items, start=1):
        pose = item["pose"]
        rpy = (pose["roll"], pose["pitch"], pose["yaw"])
        centre, rotation = camera.world_pose([pose[k] for k in "xyz"], rpy)
        sample = item.get("sample_id") or f"{number:06d}"
        if check and not planner.clear(centre[None], np.array([rpy]))[0]:
            refused.append(sample)
            continue
        content = planner.content(centre, rpy)
        distance, incidence = _axis_view(scene, planner, centre, rotation, rpy)
        labels = planner.describe(centre, rpy, distance if distance else 1.0)[0]
        block = planner.block_for(labels[3])
        poses.append({
            "sample_id": sample, "pose": rounded(pose, 6), "velocity": item.get("velocity"),
            "stamp": item.get("stamp"), "category": "replay", "target": None, "hard_kind": None,
            "pass": labels[0], "direction": labels[1], "block": block.index if block else None,
            "split": block.split if block else None,
            "distance_m": round(distance, 4) if distance else None,
            "incidence_deg": round(incidence, 2) if incidence is not None else None,
            "expected": {"pipeline_fraction": round(content.pipe_pixels / (camera.width * camera.height), 4),
                         "defects": {k: round(v, 1) for k, v in sorted(content.defects.items())}}})
    if not poses:
        raise DatasetError("no usable pose: every pose lies inside or too close to an object")
    statistics = {"category": {"replay": len(poses)}, "refused": refused}
    return plan_document(kind, scene, camera, poses, blocks, settings, statistics)


def _axis_view(scene, planner, centre, rotation, rpy):
    """Distance and incidence angle where the view axis meets the pipe, or None beside it."""
    axis = rotation[:, 2]
    t = np.linspace(0.05, 8.0, 320)
    _, _, radial = scene.locate(centre + t[:, None] * axis)
    hit = np.flatnonzero(radial <= scene.radius)
    if not len(hit):
        ground = planner._ground_distance(centre, rpy)
        return (ground, None) if math.isfinite(ground) else (None, None)
    point = centre + t[hit[0]] * axis
    s, theta, _ = scene.locate(point[None])
    normal = scene.surface(s, theta)[1][0]
    return float(t[hit[0]]), math.degrees(math.acos(max(-1.0, min(1.0, float(-axis @ normal)))))
