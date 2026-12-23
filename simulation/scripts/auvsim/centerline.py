"""Pipeline centreline: straights joined by circular elbows, with a gentle vertical profile.

Frames and signs (see the platform contract): world NED, ``s`` = arc length along the centreline
(m), ``theta`` = angle around the pipe, 0 at the top and +90 deg on the right side when looking
along +s.  A point at distance ``r`` from the axis is::

    P(s, theta) = C(s) + r * (cos(theta) * U(s) + sin(theta) * N(s)),   N = T x U

``C, U, N`` are interpolated linearly between ring stations.  The section meshes use exactly these
rings, so everything placed with :meth:`PipeSurface.point` (patches, labels, welds) lies on the
real mesh and not on an ideal curve next to it.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

TABLE_STEP = 0.05  # m, sampling step of the internal tables


@dataclass(frozen=True)
class Element:
    """One plan-view element: horizontal ``length`` in m, ``angle`` in rad (> 0 turns right)."""

    kind: str  # "straight" or "elbow"
    length: float
    angle: float = 0.0


@dataclass
class Section:
    """One pipe section = one visual mesh (about 5 m, or a complete elbow)."""

    index: int
    kind: str  # "straight" or "elbow"
    s0: float
    s1: float
    stations: np.ndarray  # arc length of every mesh ring, first = s0, last = s1
    element: int
    angle_deg: float = 0.0
    run: int = 0  # pipe joint (weld to weld) this section belongs to

    @property
    def length(self) -> float:
        """Return the arc length of the section (m)."""
        return self.s1 - self.s0

    @property
    def name(self) -> str:
        """Return the entity name used in scenarios and in the segmentation map."""
        return f"pipe_{'elbow' if self.kind == 'elbow' else 'section'}_{self.index:04d}"


@dataclass(frozen=True)
class Joint:
    """A girth weld between two pipe joints."""

    index: int
    s: float
    kind: str  # "field" (inside a straight) or "elbow" (end of an elbow)
    run_before: int


def elbow(angle_deg: float, bend_radius: float) -> Element:
    """Return a circular elbow; positive angles turn right when looking along the pipe."""
    angle = math.radians(angle_deg)
    return Element("elbow", abs(angle) * bend_radius, angle)


class PlanPath:
    """Horizontal path made of straights and arcs, extended straight beyond both ends."""

    def __init__(self, elements: Sequence[Element], x0: float = 0.0, y0: float = 0.0,
                 heading: float = 0.0) -> None:
        self.elements = list(elements)
        starts, poses = [0.0], [(x0, y0, heading)]
        for e in self.elements:
            x, y, psi = self._advance(poses[-1], e, np.array([e.length]))
            poses.append((float(x[0]), float(y[0]), float(psi[0])))
            starts.append(starts[-1] + e.length)
        self.starts = np.array(starts)
        self.poses = poses

    @staticmethod
    def _advance(pose, e: Element, t: np.ndarray):
        x0, y0, psi0 = pose
        if e.kind == "straight" or e.angle == 0.0:
            return x0 + t * math.cos(psi0), y0 + t * math.sin(psi0), np.full_like(t, psi0)
        k = e.angle / e.length
        psi = psi0 + k * t
        return (x0 + (np.sin(psi) - math.sin(psi0)) / k,
                y0 - (np.cos(psi) - math.cos(psi0)) / k, psi)

    @property
    def length(self) -> float:
        """Return the horizontal length (m)."""
        return float(self.starts[-1])

    def evaluate(self, sigma: np.ndarray):
        """Return x, y and heading (rad) at horizontal arc length ``sigma`` (any real numbers)."""
        sigma = np.atleast_1d(np.asarray(sigma, dtype=float))
        k = np.searchsorted(self.starts, sigma, side="right") - 1
        k = np.clip(k, 0, len(self.elements) - 1)
        x, y, psi = np.empty_like(sigma), np.empty_like(sigma), np.empty_like(sigma)
        for i, e in enumerate(self.elements):
            pick = (k == i) & (sigma >= 0) & (sigma <= self.length)
            if pick.any():
                x[pick], y[pick], psi[pick] = self._advance(self.poses[i], e,
                                                            sigma[pick] - self.starts[i])
        for pick, pose, origin in ((sigma < 0, self.poses[0], 0.0),
                                   (sigma > self.length, self.poses[-1], self.length)):
            if pick.any():
                t = sigma[pick] - origin
                x[pick] = pose[0] + t * math.cos(pose[2])
                y[pick] = pose[1] + t * math.sin(pose[2])
                psi[pick] = pose[2]
        return x, y, psi


class Axis:
    """Smooth centreline in 3D.

    ``target_depth(x, y)`` gives the wanted depth of the axis (m, positive down); it is low-pass
    filtered along the path (Gaussian, ``smoothing`` m) and flattened if needed so that the slope
    stays below ``max_slope`` and the vertical radius above ``min_radius``.
    """

    def __init__(self, path: PlanPath, target_depth: Callable, smoothing: float = 3.0,
                 max_slope: float = math.radians(6.0), min_radius: float = 40.0,
                 extension: float = 8.0) -> None:
        self.path = path
        pad = extension + 4.0 * smoothing + 1.0
        count = int(round((path.length + 2 * pad) / TABLE_STEP))
        sigma = np.linspace(-pad, path.length + pad, count + 1)
        h = sigma[1] - sigma[0]
        x, y, _ = path.evaluate(sigma)
        z = np.asarray(target_depth(x, y), dtype=float)
        half = int(math.ceil(4.0 * smoothing / h))
        kernel = np.exp(-0.5 * (np.arange(-half, half + 1) * h / smoothing) ** 2)
        kernel /= kernel.sum()
        z = np.convolve(np.pad(z, half, mode="edge"), kernel, mode="valid")
        inner = (sigma >= -1.0) & (sigma <= path.length + 1.0)
        slope, bend = np.gradient(z, h), np.gradient(np.gradient(z, h), h)
        worst = max(np.abs(slope[inner]).max() / math.tan(0.97 * max_slope),
                    np.abs(bend[inner]).max() * min_radius * 1.03)
        self.flattening = 1.0
        if worst > 1.0:
            self.flattening = 1.0 / worst
            z = z.mean() + (z - z.mean()) / worst
            slope = slope / worst
        speed = np.hypot(1.0, slope)
        s = np.concatenate([[0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * h)])
        s -= np.interp(0.0, sigma, s)
        self._sigma, self._z, self._slope, self._s = sigma, z, slope, s
        self.length = float(np.interp(path.length, sigma, s))
        self.vertical_curvature = np.abs(np.gradient(slope, h)) / speed ** 3

    def sigma(self, s: np.ndarray) -> np.ndarray:
        """Convert 3D arc length to horizontal arc length."""
        return np.interp(np.atleast_1d(s), self._s, self._sigma)

    def s_of_sigma(self, sigma) -> np.ndarray:
        """Convert horizontal arc length to 3D arc length."""
        return np.interp(np.atleast_1d(sigma), self._sigma, self._s)

    def frame(self, s: np.ndarray):
        """Return centre, tangent, up vector and right vector (each N x 3) at arc length ``s``."""
        sigma = self.sigma(s)
        x, y, psi = self.path.evaluate(sigma)
        z = np.interp(sigma, self._sigma, self._z)
        slope = np.interp(sigma, self._sigma, self._slope)
        c = np.stack([x, y, z], 1)
        t = np.stack([np.cos(psi), np.sin(psi), slope], 1)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        u = np.array([0.0, 0.0, -1.0]) + t * t[:, 2:3]
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        return c, t, u, np.cross(t, u)

    def curvature_between(self, s0: float, s1: float) -> float:
        """Return the largest vertical curvature (1/m) between two stations."""
        pick = (self._s >= s0 - TABLE_STEP) & (self._s <= s1 + TABLE_STEP)
        return float(self.vertical_curvature[pick].max())

    def slope_and_radius(self) -> tuple[float, float]:
        """Return the largest slope (rad) and the smallest vertical radius (m) of the pipe."""
        pick = (self._sigma >= 0) & (self._sigma <= self.path.length)
        return (float(np.arctan(np.abs(self._slope[pick])).max()),
                float(1.0 / max(self.vertical_curvature[pick].max(), 1e-9)))


def split_sections(axis: Axis, section_length: float, joint_length: float, max_ring_step_deg: float,
                   sagitta: float) -> tuple[list[Section], list[Joint]]:
    """Cut the line into sections, pipe joints (runs) and girth welds.

    Straights are cut into equal sections of about ``section_length``.  A field weld follows every
    pipe joint of at most ``joint_length``; both ends of every elbow are welded.  Ring stations on
    straights are placed so that the chord error of the vertical profile stays below ``sagitta``.
    """
    bounds = axis.s_of_sigma(axis.path.starts)
    bounds[0] = 0.0
    sections: list[Section] = []
    joints: list[Joint] = []
    run = 0
    for i, e in enumerate(axis.path.elements):
        a, b = float(bounds[i]), float(bounds[i + 1])
        if i:
            kinds = (e.kind, axis.path.elements[i - 1].kind)
            joints.append(Joint(len(joints), a, "elbow" if "elbow" in kinds else "field", run))
            run += 1
        if e.kind == "elbow":
            rings = int(math.ceil(abs(math.degrees(e.angle)) / max_ring_step_deg - 1e-9)) + 1
            sections.append(Section(len(sections), "elbow", a, b, np.linspace(a, b, rings), i,
                                    math.degrees(e.angle), run))
            continue
        count = max(1, int(round((b - a) / section_length)))
        per_joint = max(1, int(joint_length / ((b - a) / count) + 1e-9))
        edges = np.linspace(a, b, count + 1)
        for k in range(count):
            if k and k % per_joint == 0:
                joints.append(Joint(len(joints), float(edges[k]), "field", run))
                run += 1
            s0, s1 = float(edges[k]), float(edges[k + 1])
            step = math.sqrt(8.0 * sagitta / max(axis.curvature_between(s0, s1), 1e-6))
            spans = max(1, int(math.ceil((s1 - s0) / step)))
            sections.append(Section(len(sections), "straight", s0, s1,
                                    np.linspace(s0, s1, spans + 1), i, 0.0, run))
    return sections, joints


class PipeSurface:
    """Exact surface of the section meshes (linear interpolation between ring stations)."""

    def __init__(self, axis: Axis, sections: Sequence[Section], radius: float) -> None:
        self.radius = radius
        self.sections = list(sections)
        s = np.concatenate([sec.stations[:-1] for sec in sections] + [sections[-1].stations[-1:]])
        self.s = s
        self.c, self.t, self.u, self.n = axis.frame(s)
        self.length = float(s[-1])
        self._bounds = np.array([sec.s0 for sec in sections])

    def section_at(self, s: float) -> Section:
        """Return the section that contains arc length ``s``."""
        k = int(np.clip(np.searchsorted(self._bounds, s, side="right") - 1, 0,
                        len(self.sections) - 1))
        return self.sections[k]

    def frame(self, s: np.ndarray):
        """Return interpolated centre, tangent, up and right vectors (N x 3 each)."""
        s = np.atleast_1d(np.asarray(s, dtype=float))
        i = np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.s) - 2)
        w = ((s - self.s[i]) / (self.s[i + 1] - self.s[i]))[:, None]
        # stations must reproduce the stored ring bit by bit
        return tuple(np.where(w == 0.0, a[i], np.where(w == 1.0, a[i + 1],
                                                       a[i] + w * (a[i + 1] - a[i])))
                     for a in (self.c, self.t, self.u, self.n))

    def point(self, s: np.ndarray, theta: np.ndarray, offset: np.ndarray | float = 0.0):
        """Return points (N x 3, world NED) and outward unit normals for (s, theta) pairs."""
        c, _, u, n = self.frame(s)
        theta = np.atleast_1d(np.asarray(theta, dtype=float))
        radial = np.cos(theta)[:, None] * u + np.sin(theta)[:, None] * n
        r = np.broadcast_to(self.radius + np.asarray(offset, dtype=float), theta.shape)
        normal = radial / np.linalg.norm(radial, axis=1, keepdims=True)
        return c + r[:, None] * radial, normal

    def polyline(self, max_step: float):
        """Return stations (including every ring) with a spacing of at most ``max_step`` metres."""
        parts = []
        for a, b in zip(self.s[:-1], self.s[1:]):
            count = max(1, int(math.ceil((b - a) / max_step - 1e-9)))
            parts.append(np.linspace(a, b, count + 1)[:-1])
        return np.concatenate(parts + [self.s[-1:]])


def write_centerline(path: Path, surface: PipeSurface, max_step: float = 0.5) -> int:
    """Write ``centerline.csv`` (points of the real mesh axis); returns the number of rows."""
    s = surface.polyline(max_step)
    c, t, u, _ = surface.frame(s)
    t = t / np.linalg.norm(t, axis=1, keepdims=True)
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("s,x,y,z,tx,ty,tz,ux,uy,uz,section_id,kind".split(","))
        for k, sk in enumerate(s):
            section = surface.section_at(float(sk))
            w.writerow([f"{sk:.5f}", *(f"{v + 0.0:.5f}" for v in c[k]),
                        *(f"{v + 0.0:.7f}" for v in t[k]), *(f"{v + 0.0:.7f}" for v in u[k]),
                        section.index, section.kind])
    return len(s)


def read_centerline(path: Path) -> dict[str, np.ndarray]:
    """Read ``centerline.csv`` into arrays: s, c, t, u, section_id, kind."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))


    def columns(*names: str) -> np.ndarray:
        return np.array([[float(r[n]) for n in names] for r in rows])

    return {"s": columns("s")[:, 0], "c": columns("x", "y", "z"), "t": columns("tx", "ty", "tz"),
            "u": columns("ux", "uy", "uz"), "kind": np.array([r["kind"] for r in rows]),
            "section_id": np.array([int(r["section_id"]) for r in rows])}


def self_distance(xy: np.ndarray, s: np.ndarray, window: float) -> float:
    """Return the smallest distance between points whose arc-length distance exceeds ``window``."""
    best = math.inf
    for k in range(0, len(s), 256):
        d = np.linalg.norm(xy[k:k + 256, None, :] - xy[None, :, :], axis=2)
        d[np.abs(s[k:k + 256, None] - s[None, :]) <= window] = math.inf
        best = min(best, float(d.min()))
    return best


def random_route(rng: np.random.Generator, total: float, straights: int, angle_deg: Sequence[float],
                 straight_m: Sequence[float], bend_radius: float, heading_limit_deg: float,
                 clearance: float) -> list[Element]:
    """Return a random line with ``straights`` straights and one elbow less.

    The heading stays within +-``heading_limit_deg`` of the start heading, which keeps the line from
    turning back on itself; the clearance between distant parts is checked anyway.
    """
    lo, hi = angle_deg
    for _ in range(500):
        heading, angles = 0.0, []
        for _ in range(straights - 1):
            size = rng.uniform(lo, hi)
            sign = 1.0 if rng.random() < 0.5 else -1.0
            if abs(heading + sign * size) > heading_limit_deg:
                sign = -sign
            if abs(heading + sign * size) > heading_limit_deg:
                size, sign = lo + 0.2 * (hi - lo), -math.copysign(1.0, heading)
            angles.append(sign * size)
            heading += sign * size
        arcs = sum(math.radians(abs(a)) for a in angles) * bend_radius
        lengths = rng.uniform(straight_m[0], straight_m[1], straights)
        lengths *= (total - arcs) / lengths.sum()
        if lengths.min() < 0.8 * straight_m[0] or lengths.max() > 1.25 * straight_m[1]:
            continue
        elements = []
        for k, length in enumerate(lengths):
            elements.append(Element("straight", float(length)))
            if k < len(angles):
                elements.append(elbow(angles[k], bend_radius))
        path = PlanPath(elements)
        sigma = np.arange(0.0, path.length, 1.0)
        x, y, _ = path.evaluate(sigma)
        if self_distance(np.stack([x, y], 1), sigma, 3.0 * clearance) >= clearance * 1.05:
            return elements
    raise RuntimeError("no route satisfies the constraints; relax the preset")


def with_total_length(elements: Sequence[Element], total: float, build: Callable[[PlanPath], Axis]
                      ) -> Axis:
    """Return the axis whose 3D length equals ``total`` by adjusting the last straight."""
    elements = list(elements)
    if elements[-1].kind != "straight":
        raise ValueError("the route must end with a straight")
    axis = build(PlanPath(elements))
    for _ in range(6):
        error = total - axis.length
        if abs(error) < 1e-5:
            break
        length = elements[-1].length + error
        if length <= 1.0:
            raise ValueError("the route is longer than the requested total length")
        elements[-1] = Element("straight", length)
        axis = build(PlanPath(elements))
    return axis


@dataclass
class PathIndex:
    """Nearest-point queries on the plan view of a dense polyline."""

    xy: np.ndarray
    s: np.ndarray
    stride: int = 8
    _coarse: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self._coarse = np.arange(0, len(self.s), self.stride)

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (s, signed lateral distance) of plan points; positive = right of the line."""
        points = np.asarray(points, dtype=float)
        s_out, d_out = np.empty(len(points)), np.empty(len(points))
        a, b = self.xy[:-1], self.xy[1:]
        edge = b - a
        size2 = np.maximum((edge ** 2).sum(1), 1e-18)
        reach = np.arange(-self.stride - 1, self.stride + 2)
        for k in range(0, len(points), 4096):
            p = points[k:k + 4096]
            d2 = ((p[:, None, :] - self.xy[self._coarse][None, :, :]) ** 2).sum(2)
            i = np.clip(self._coarse[d2.argmin(1)][:, None] + reach, 0, len(a) - 1)
            rel = p[:, None, :] - a[i]
            w = np.clip((rel * edge[i]).sum(2) / size2[i], 0.0, 1.0)
            off = rel - w[..., None] * edge[i]
            j = (off ** 2).sum(2).argmin(1)
            row = np.arange(len(p))
            e, o, m = edge[i[row, j]], rel[row, j], i[row, j]
            side = np.sign(e[:, 0] * o[:, 1] - e[:, 1] * o[:, 0])
            d_out[k:k + 4096] = np.linalg.norm(off[row, j], axis=1) * np.where(side < 0, -1.0, 1.0)
            s_out[k:k + 4096] = self.s[m] + w[row, j] * (self.s[m + 1] - self.s[m])
        return s_out, d_out
