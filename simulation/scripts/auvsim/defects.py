"""Cracks, corrosion and stains: vector shape first, then label mesh and texture from that shape.

Local defect coordinates are millimetres on the unrolled pipe surface: ``x`` along +s and ``y``
along +theta, origin at the defect centre: ``s = s0 + x/1000``, ``theta = theta0 + y/(1000 R)``.

* crack: polylines with an opening width per vertex; the filled area is the strip between the two
  crack faces;
* corrosion and stains: closed outlines (outer ring followed by its holes), possibly many islands.

The texture is painted from the same polygons that make the label mesh, therefore the label covers
exactly the painted opening or the painted corroded metal.  The shapes describe what a camera sees:
they carry no structural depth (``visual_only``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np

from . import objio
from . import pipe_textures as tex
from .pipe_textures import blend, noise, ramp, smoothstep

CRACK_SUBTYPES = ("hairline", "longitudinal", "circumferential", "branched", "short", "cluster")
CORROSION_SUBTYPES = ("localized", "pitting", "general", "irregular_patch")
STAIN_SUBTYPES = ("algae", "sediment", "dark_smear", "rub_mark")

# width of the painted surroundings (rust film, chips, fine detail) around the shape, mm
MARGIN_MM = {"crack": 16.0, "corrosion": 22.0, "stain": 24.0}


@dataclass(frozen=True)
class SizeRule:
    """Truncated log-normal size distributions: (median, sigma of ln, minimum, maximum).

    ``length`` and ``width`` are millimetres.  For cracks ``width`` is the largest opening; it is
    raised to ``narrowest_opening`` (clusters: at least 0.5 mm) so that the texture can resolve it.
    For corrosion and stains ``width`` is the ratio width/length.  The medians are assumptions
    chosen so that small defects are the most frequent ones; they are not inspection statistics.
    """

    length: tuple[float, float, float, float]
    width: tuple[float, float, float, float]
    angle: tuple[float, float]  # mean and spread of the orientation (deg), 0 = along the pipe


SIZE_RULES: dict[str, SizeRule] = {
    "hairline": SizeRule((85, 0.55, 20, 300), (0.55, 0.35, 0.3, 1.0), (0, 90)),
    "longitudinal": SizeRule((190, 0.60, 60, 900), (1.6, 0.50, 0.6, 6.0), (0, 10)),
    "circumferential": SizeRule((160, 0.55, 50, 700), (1.5, 0.45, 0.6, 5.0), (90, 10)),
    "branched": SizeRule((150, 0.50, 60, 500), (1.7, 0.45, 0.8, 5.0), (0, 90)),
    "short": SizeRule((38, 0.30, 20, 60), (1.1, 0.40, 0.5, 3.0), (0, 90)),
    "cluster": SizeRule((80, 0.45, 30, 220), (0.75, 0.35, 0.35, 1.5), (0, 14)),
    "localized": SizeRule((75, 0.50, 20, 260), (0.70, 0.20, 0.45, 1.0), (0, 90)),
    "pitting": SizeRule((110, 0.55, 25, 420), (0.60, 0.25, 0.35, 1.0), (0, 90)),
    "general": SizeRule((330, 0.45, 160, 900), (0.55, 0.20, 0.35, 0.9), (0, 25)),
    "irregular_patch": SizeRule((140, 0.55, 50, 600), (0.62, 0.22, 0.35, 1.0), (0, 90)),
    "algae": SizeRule((180, 0.45, 70, 520), (0.42, 0.25, 0.2, 0.8), (90, 14)),
    "sediment": SizeRule((210, 0.40, 90, 560), (0.55, 0.20, 0.3, 0.9), (0, 30)),
    "dark_smear": SizeRule((150, 0.45, 50, 420), (0.30, 0.30, 0.12, 0.6), (0, 90)),
    "rub_mark": SizeRule((230, 0.45, 80, 620), (0.05, 0.30, 0.02, 0.12), (0, 90)),
}

# outline vertices allowed per area defect: enough for a natural border, few enough for the budget
OUTLINE_POINTS = {"localized": 150, "irregular_patch": 230, "general": 420}


@dataclass
class Shape:
    """Vector description of one defect or stain in local millimetres."""

    cls: str  # "crack", "corrosion" or "stain"
    subtype: str
    lines: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)  # points, widths
    islands: list[list[np.ndarray]] = field(default_factory=list)  # [outer, hole, hole, ...]
    orientation_deg: float = 0.0
    length_mm: float = 0.0
    width_max_mm: float = 0.0
    narrowest_mm: float = 0.0  # smallest nominal opening of all lines (cracks only)
    severity: float = 0.5  # 0..1, drives the look only

    def strips(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return the two crack faces (left, right) of every line."""
        return [strip_edges(p, w) for p, w in self.lines]

    def quads(self) -> np.ndarray:
        """Return the opening of a crack as K x 4 x 2 counter-clockwise quadrilaterals."""
        return np.concatenate([np.stack([right[:-1], right[1:], left[1:], left[:-1]], 1)
                               for left, right in self.strips()])

    def rings(self) -> list[np.ndarray]:
        """Return all outlines and holes of an area defect."""
        return [ring for island in self.islands for ring in island]

    def bounds(self) -> tuple[float, float, float, float]:
        """Return x0, y0, x1, y1 of the shape."""
        points = (self.quads().reshape(-1, 2) if self.lines
                  else np.vstack([island[0] for island in self.islands]))
        return (*points.min(0).tolist(), *points.max(0).tolist())

    def area_mm2(self) -> float:
        """Return the area of the vector shape."""
        if self.lines:
            q = self.quads()
            d1, d2 = q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]
            return float(0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum())
        return float(sum(abs(ring_area(r)) * (1 if k == 0 else -1)
                         for island in self.islands for k, r in enumerate(island)))


def ring_area(ring: np.ndarray) -> float:
    """Return the signed area of a closed ring (first point not repeated)."""
    x, y = ring[:, 0], ring[:, 1]
    return float(0.5 * (x * np.roll(y, -1) - np.roll(x, -1) * y).sum())


def lognormal(rng: np.random.Generator, rule: tuple[float, float, float, float]) -> float:
    """Draw from a truncated log-normal distribution."""
    median, sigma, low, high = rule
    for _ in range(100):
        value = median * math.exp(sigma * rng.standard_normal())
        if low <= value <= high:
            return float(value)
    return float(np.clip(median, low, high))


def rotate(points: np.ndarray, angle: float) -> np.ndarray:
    """Rotate points by ``angle`` (rad, counter-clockwise from +x to +y)."""
    c, s = math.cos(angle), math.sin(angle)
    return points @ np.array([[c, s], [-s, c]])


# --- crack geometry ------------------------------------------------------------------------------
def _smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing along axis 0 with mirrored ends."""
    if sigma < 0.3:
        return values
    half = max(1, int(math.ceil(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    k /= k.sum()
    v = values.reshape(len(values), -1)
    pad = np.pad(v, ((half, half), (0, 0)), mode="reflect", reflect_type="odd") if len(v) > half \
        else np.pad(v, ((half, half), (0, 0)), mode="edge")
    out = np.stack([np.convolve(pad[:, c], k, mode="valid") for c in range(v.shape[1])], 1)
    return out.reshape(values.shape)


def strip_edges(points: np.ndarray, widths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the left and right face of a crack line.

    Normals come from a path smoothed over about one opening width, so the faces of a wide jagged
    crack do not fold over each other.
    """
    step = float(np.linalg.norm(np.diff(points, axis=0), axis=1).mean())
    soft = _smooth(points, 0.75 * float(widths.max()) / max(step, 1e-6))
    t = np.gradient(soft, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    n = np.stack([-t[:, 1], t[:, 0]], 1) * (0.5 * widths[:, None])
    return points + n, points - n


def _noise1(rng: np.random.Generator, n: int, step: float, lo: float, hi: float) -> np.ndarray:
    """Return 1D noise (unit variance) with wavelengths between ``lo`` and ``hi`` mm."""
    x = np.arange(n) * step
    count = 24
    lam = np.exp(rng.uniform(math.log(lo), math.log(hi), count))
    amp = (lam / hi) ** 0.35 * rng.normal(size=count)
    out = np.sin(2 * math.pi * x[:, None] / lam + rng.uniform(0, 2 * math.pi, count)) @ amp
    return out / max(math.sqrt(0.5 * float((amp ** 2).sum())), 1e-9)


def fracture_line(rng: np.random.Generator, length: float, width: float, step: float,
                  wander: float = 0.016) -> tuple[np.ndarray, np.ndarray]:
    """Return a jagged line of ``length`` mm along +x with its opening profile.

    The path is the sum of a slow drift, an angular zigzag (corners every few millimetres, as in a
    brittle coating) and fine jaggedness.  The opening closes towards both tips.
    """
    n = max(7, int(round(length / step)) + 1)
    x = np.linspace(-0.5 * length, 0.5 * length, n)
    h = x[1] - x[0]
    ends = np.minimum(np.linspace(0, 1, n), np.linspace(1, 0, n))
    drift = min(wander * length, 9.0) * _noise1(rng, n, h, max(0.25 * length, 12), 1.6 * length)
    corners = [0.0]
    while corners[-1] < length:
        corners.append(corners[-1] + float(np.exp(rng.normal(math.log(4.5 + 0.02 * length), 0.5))))
    zig = np.interp(x + 0.5 * length, corners, rng.normal(0, 1, len(corners)))
    y = drift + zig * min(0.30 + 0.0022 * length, 1.3) + 0.13 * rng.standard_normal(n)
    y -= np.interp(x, [x[0], x[-1]], [y[0], y[-1]])
    slow = 0.5 + 0.5 * np.tanh(0.9 * _noise1(rng, n, h, 10, max(0.7 * length, 25)))
    fast = np.clip(1.0 + 0.20 * _noise1(rng, n, h, 2 * h, 9), 0.5, 1.5)
    tip = np.clip(ends / rng.uniform(0.18, 0.42), 0, 1) ** rng.uniform(0.55, 0.9)
    w = tip * (0.45 + 0.55 * slow) * fast
    w = width * w / w.max()
    return np.stack([x, y], 1), np.maximum(w, min(0.16 * width, 0.25))


def _step(length: float) -> float:
    """Return the vertex spacing along a crack line (mm)."""
    return float(np.clip(length / 110.0, 0.9, 3.0))


def narrowest_opening(length: float) -> float:
    """Return the smallest nominal opening (mm) used for a crack of ``length`` mm."""
    return float(np.clip(0.22 + 0.0021 * length, 0.3, 0.9))


def _branch(rng: np.random.Generator, points: np.ndarray, widths: np.ndarray, length: float,
            side: float, floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Return a branch that starts on the face of an existing line and runs out to a tip.

    Its opening at the root is 0.5-0.8 of the parent opening, but at least ``floor``.
    """
    n = len(points)
    i = int(rng.integers(int(0.15 * n), max(int(0.85 * n), int(0.15 * n) + 1)))
    j, k = max(i - 3, 0), min(i + 3, n - 1)
    base = math.atan2(points[k, 1] - points[j, 1], points[k, 0] - points[j, 0])
    if rng.random() < 0.4:
        base += math.pi
    angle = side * math.radians(rng.uniform(28, 68))
    line, w = fracture_line(rng, length, 1.0, _step(length), 0.03)
    line = line - line[0]
    root = float(max(rng.uniform(0.5, 0.8) * widths[i], floor))
    t = np.linspace(0, 1, len(line))
    w = (1.0 - 0.82 * t) * np.clip(0.75 + 0.25 * w / w.max(), 0, 1)
    w *= root / w.max()
    start = 0.4 * widths[i] / max(math.sin(abs(angle)), 0.3)
    line = rotate(line + (start, 0.0), base + angle) + points[i]
    return line, np.maximum(w, 0.16)


def _grow(rng: np.random.Generator, parent: tuple, length: float, side: float, floor: float,
          lines: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray] | None:
    """Return a branch that does not run into any existing line, or None after 15 attempts."""
    cloud = np.vstack([p for p, _ in lines])
    gap = 2.5 + float(max(w.max() for _, w in lines))
    for _ in range(15):
        line, w = _branch(rng, *parent, length, side, floor)
        away = np.linalg.norm(line - line[0], axis=1)
        free = away > 3.0 * gap  # near the root it touches its parent, of course
        distance = np.sqrt(((line[free, None, :] - cloud[None]) ** 2).sum(2)).min(initial=np.inf)
        if distance > gap:
            return line, w
    return None


def make_crack(subtype: str, rng: np.random.Generator, length: float | None = None,
               width: float | None = None) -> Shape:
    """Create the vector shape of a crack."""
    rule = SIZE_RULES[subtype]
    length = lognormal(rng, rule.length) if length is None else float(length)
    width = lognormal(rng, rule.width) if width is None else float(width)
    # the texture needs 3 texels across every line, so long cracks are never extremely fine
    floor = narrowest_opening(length)
    width = max(width, floor)
    mean, spread = rule.angle
    angle = rng.uniform(mean - spread, mean + spread) if spread >= 45 else np.clip(
        rng.normal(mean, 0.5 * spread), mean - spread, mean + spread)
    lines: list[tuple[np.ndarray, np.ndarray]] = []
    if subtype == "cluster":
        floor = max(floor, 0.5)  # a colony covers a wide area, see PatchLayout
        width = max(width, floor)
        count = int(rng.integers(3, 9))
        gap = float(rng.uniform(5, 16))
        offsets = np.sort(rng.uniform(-0.5, 0.5, count) + np.arange(count) - 0.5 * (count - 1))
        for k, off in enumerate(offsets):
            size = length if k == count // 2 else float(np.clip(length * rng.uniform(0.35, 0.95),
                                                                20, None))
            w = width if k == count // 2 else max(floor, width * rng.uniform(0.5, 1.0))
            p, prof = fracture_line(rng, size, w, _step(size), min(0.012, 0.18 * gap / size))
            p = rotate(p, math.radians(float(np.clip(rng.normal(0, 3.5), -9, 9))))
            lines.append((p + (rng.uniform(-0.3, 0.3) * length, off * gap), prof))
    else:
        main = fracture_line(rng, length, width, _step(length))
        lines.append(main)
        count = {"branched": int(rng.integers(2, 6)), "short": int(rng.random() < 0.15),
                 "hairline": int(rng.random() < 0.3)}.get(subtype, int(rng.random() < 0.35))
        side = 1.0 if rng.random() < 0.5 else -1.0
        for _ in range(count):
            size = float(np.clip(length * rng.uniform(0.14, 0.42), 8, 220))
            twig = _grow(rng, main, size, side, floor, lines)
            if twig is None:
                continue
            lines.append(twig)
            side = -side if rng.random() < 0.7 else side
            if subtype == "branched" and size > 40 and rng.random() < 0.55:
                second = _grow(rng, twig, 0.45 * size, side, floor, lines)
                if second is not None:
                    lines.append(second)
    lines = [(rotate(p, math.radians(angle)), w) for p, w in lines]
    shape = Shape("crack", subtype, lines, orientation_deg=float((angle + 90) % 180 - 90))
    x0, y0, x1, y1 = shape.bounds()
    shape.lines = [(p - (0.5 * (x0 + x1), 0.5 * (y0 + y1)), w) for p, w in shape.lines]
    lengths = [float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for p, _ in shape.lines]
    shape.length_mm = max(lengths) if subtype == "cluster" else lengths[0]
    shape.width_max_mm = float(max(w.max() for _, w in shape.lines))
    shape.narrowest_mm = float(min(w.max() for _, w in shape.lines))
    severity = 0.25 + 0.16 * shape.width_max_mm + rng.uniform(-0.2, 0.2)
    shape.severity = float(np.clip(severity, 0, 1))
    return shape


# --- corrosion and stain geometry ----------------------------------------------------------------
def _outlines(mask: np.ndarray, step: float, origin: tuple[float, float], max_points: int,
              min_area: float, min_hole: float) -> list[list[np.ndarray]]:
    """Trace a mask (row 0 = largest y) into simplified polygons in millimetres."""
    contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []
    kernel = np.exp(-0.5 * (np.arange(-4, 5) / 1.4) ** 2)
    kernel /= kernel.sum()
    keep, smooth = [], []
    for i, c in enumerate(contours):
        p = c.reshape(-1, 2).astype(np.float64)
        limit = min_area if tree[0][i][3] < 0 else min_hole
        keep.append(len(p) >= 8 and abs(ring_area(p)) * step * step >= limit)
        if len(p) > 12:
            q = np.vstack([p[-6:], p, p[:6]])
            p = np.stack([np.convolve(q[:, d], kernel, mode="same")[6:-6] for d in range(2)], 1)
        smooth.append(p)
    tolerance = 0.40
    while True:
        rings = [cv2.approxPolyDP(p.astype(np.float32).reshape(-1, 1, 2), tolerance,
                                  True).reshape(-1, 2).astype(float) if k else None
                 for p, k in zip(smooth, keep)]
        if sum(len(r) for r in rings if r is not None) <= max_points or tolerance > 6:
            break
        tolerance *= 1.2

    def ring_mm(k: int, sign: float) -> np.ndarray | None:
        if rings[k] is None or len(rings[k]) < 3:
            return None
        ring = np.stack([origin[0] + (rings[k][:, 0] + 0.5) * step,
                         origin[1] - (rings[k][:, 1] + 0.5) * step], 1)
        return ring if ring_area(ring) * sign > 0 else ring[::-1]

    islands = []
    for i in range(len(contours)):
        outer = ring_mm(i, 1.0) if tree[0][i][3] < 0 else None
        if outer is None:
            continue
        parts, child = [outer], tree[0][i][2]
        while child >= 0:
            hole = ring_mm(child, -1.0)
            if hole is not None:
                parts.append(hole)
            child = tree[0][child][0]
        islands.append(parts)
    return sorted(islands, key=lambda p: -abs(ring_area(p[0])))


def _finish_area_shape(shape: Shape) -> Shape:
    """Centre the outlines and measure length, width and orientation."""
    points = np.vstack([island[0] for island in shape.islands])
    centre = 0.5 * (points.min(0) + points.max(0))
    shape.islands = [[ring - centre for ring in island] for island in shape.islands]
    (_, (a, b), angle) = cv2.minAreaRect((points - centre).astype(np.float32))
    if b > a:
        a, b, angle = b, a, angle + 90.0
    shape.length_mm, shape.width_max_mm = float(a), float(b)
    shape.orientation_deg = float((angle + 90) % 180 - 90)
    return shape


def make_pits(rng: np.random.Generator, length: float, ratio: float, angle: float) -> list:
    """Return the outlines of a pit colony: many small round islands, dense in the middle."""
    a, b = 0.5 * length, 0.5 * length * ratio
    target = int(np.clip(rng.lognormal(math.log(7 + 0.16 * length), 0.35), 6, 90))
    centres: list[tuple[float, float, float]] = []
    parents = rng.normal(0, 0.42, (max(1, target // 12), 2))
    for _ in range(target * 25):
        if len(centres) >= target:
            break
        parent = parents[int(rng.integers(len(parents)))]
        p = parent + rng.normal(0, 0.34, 2) if rng.random() < 0.75 else rng.uniform(-1, 1, 2)
        if (p ** 2).sum() > 1:
            continue
        r = float(np.clip(np.exp(rng.normal(math.log(2.1), 0.55)), 0.8, min(8.0, 0.16 * length)))
        x, y = p[0] * a, p[1] * b
        if all((x - u) ** 2 + (y - v) ** 2 > (r + q + 0.7) ** 2 for u, v, q in centres):
            centres.append((x, y, r))
    islands = []
    for x, y, r in centres:
        n = int(np.clip(round(6 + 1.5 * r), 7, 16))
        t = np.linspace(0, 2 * math.pi, n, endpoint=False)
        radius = r * (1 + 0.13 * np.sin(2 * t + rng.uniform(0, 6.3)) * rng.uniform(0.3, 1)
                      + 0.09 * rng.normal(size=n))
        ring = np.stack([x + radius * np.cos(t), y + radius * np.sin(t)], 1)
        islands.append([rotate(ring, math.radians(angle))])
    return islands


def make_area(cls: str, subtype: str, rng: np.random.Generator,
              length: float | None = None) -> Shape:
    """Create the outline of a corrosion area or of a stain."""
    rule = SIZE_RULES[subtype]
    length = lognormal(rng, rule.length) if length is None else float(length)
    ratio = lognormal(rng, rule.width)
    mean, spread = rule.angle
    angle = float(rng.uniform(mean - spread, mean + spread))
    shape = Shape(cls, subtype, severity=float(rng.uniform(0.25, 1.0)))
    if subtype == "pitting":
        shape.islands = make_pits(rng, length, ratio, angle)
        return _finish_area_shape(shape)
    if subtype == "rub_mark":  # a bundle of thin strands, as a rope or wire leaves behind
        path, _ = fracture_line(rng, length, 1.0, 4.0, 0.03)
        path = np.stack([path[:, 0], _smooth(path[:, 1:], 5.0)[:, 0]], 1)
        spread_mm = max(2.0, 0.5 * ratio * length)
        for k in range(int(rng.integers(4, 9))):
            n = len(path)
            size = int(n * (rng.uniform(0.6, 0.95) if k == 0 else rng.uniform(0.15, 0.7)))
            first = int(rng.integers(0, max(n - size, 1)))
            piece = path[first:first + max(size, 4)]
            offset = 0.0 if k == 0 else float(rng.normal(0, 0.55 * spread_mm))
            width = float(rng.uniform(0.9, 3.4))
            taper = np.sin(np.linspace(0.1, math.pi - 0.1, len(piece))) ** 0.5
            left, right = strip_edges(piece + (0.0, offset), width * taper)
            ring = rotate(np.vstack([left, right[::-1]]), math.radians(angle))
            shape.islands.append([ring if ring_area(ring) > 0 else ring[::-1]])
        return _finish_area_shape(shape)

    for _ in range(12):
        rx, ry = 0.5 * length, 0.5 * length * ratio
        size = 2.0 * math.hypot(rx, ry) * 1.35
        step = max(size / 500.0, 0.30)
        n = int(math.ceil(size / step / 4)) * 4
        axis = (np.arange(n) + 0.5) * step - 0.5 * n * step
        gx, gy = np.meshgrid(axis, -axis)
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        r = np.hypot((c * gx + s * gy) / rx, (-s * gx + c * gy) / ry)
        extent = (n * step, n * step)
        coarse = noise((n, n), extent, rng, (0.30 * length, 1.6 * length), 1.0)
        medium = noise((n, n), extent, rng, (0.07 * length, 0.32 * length), 1.0)
        fine = noise((n, n), extent, rng, (max(3 * step, 1.5), max(0.08 * length, 6)), 0.9)
        if subtype == "localized":
            f = 1.0 - r + 0.16 * coarse + 0.10 * medium + 0.045 * fine
        elif subtype == "irregular_patch":
            f = 0.95 - r + 0.33 * coarse + 0.25 * medium + 0.09 * fine
        elif subtype == "general":
            f = 0.75 * (1.0 - r ** 2.2) - 0.18 + 0.16 * coarse + 0.36 * medium + 0.12 * fine
        else:  # stains: soft outlines
            f = 1.0 - r + 0.22 * coarse + 0.12 * medium
        f = np.where(np.maximum(np.abs(gx), np.abs(gy)) > 0.5 * n * step - 3 * step, -1.0, f)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx((f > 0).astype(np.uint8), cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        smallest = max(9.0, (0.0020 if subtype == "general" else 0.0014) * length * length * ratio)
        shape.islands = _outlines(mask, step, (-0.5 * n * step, 0.5 * n * step),
                                  OUTLINE_POINTS.get(subtype, 160), smallest, smallest)
        if subtype == "localized" or cls == "stain":
            shape.islands = [shape.islands[0][:1]] if shape.islands else []
        shape.islands = shape.islands[:24]
        if shape.islands and shape.area_mm2() > 0.12 * length * length * ratio:
            shape = _finish_area_shape(shape)
            if rule.length[2] * 0.7 <= shape.length_mm <= rule.length[3] * 1.05:
                return shape
    raise RuntimeError(f"no valid outline for {subtype}, length {length:.0f} mm")


# --- canvas --------------------------------------------------------------------------------------
class Canvas:
    """Pixel grid over a rectangle of the local surface; row 0 is the largest ``y``.

    ``pad`` texels surround the visible rectangle, so that filtering near its border still finds
    valid pixels.
    """

    def __init__(self, bounds: Sequence[float], texel: float, pad: int) -> None:
        x0, y0, x1, y1 = bounds
        self.texel, self.pad = float(texel), int(pad)
        self.inner = (int(math.ceil((x1 - x0) / texel - 1e-6)),
                      int(math.ceil((y1 - y0) / texel - 1e-6)))
        self.shape = (self.inner[1] + 2 * pad, self.inner[0] + 2 * pad)
        self.x0 = x0 - pad * texel
        self.y1 = y0 + self.inner[1] * texel + pad * texel
        self.x = self.x0 + (np.arange(self.shape[1]) + 0.5) * texel
        self.y = self.y1 - (np.arange(self.shape[0]) + 0.5) * texel
        self.extent = (self.shape[0] * texel, self.shape[1] * texel)
        self.pitch = (self.texel, self.texel)

    def noise(self, rng: np.random.Generator, lo: float, hi: float, exponent: float = 1.0,
              stretch=(1.0, 1.0)) -> np.ndarray:
        """Return noise on this canvas (wavelengths in mm)."""
        h, w = (tex.fast_length(n) for n in self.shape)
        out = noise((h, w), (h * self.texel, w * self.texel), rng,
                    (max(lo, 2.2 * self.texel), hi), exponent, stretch)
        return out[:self.shape[0], :self.shape[1]]

    def fade(self, distance: np.ndarray, margin: float) -> np.ndarray:
        """Return 1 near the shape and 0 at ``margin`` mm from it and at the visible border.

        Everything that is painted on the healthy coating is multiplied by this, so the patch ends
        as a plain copy of the section texture and its border cannot be seen.
        """
        off = self.pad * self.texel
        dx = np.minimum(self.x - self.x0, self.x0 + self.extent[1] - self.x) - off
        dy = np.minimum(self.y1 - self.y, self.y - self.y1 + self.extent[0]) - off
        rim = 0.3 * margin
        return (smoothstep(0.95 * margin, 0.25 * margin, distance)
                * smoothstep(0, rim, dy)[:, None] * smoothstep(0, rim, dx)[None, :]
                ).astype(np.float32)

    def fill(self, polygons: Sequence[np.ndarray], factor: int, mode: str) -> np.ndarray:
        """Rasterise polygons on a grid ``factor`` times finer (0/255).

        ``mode``: "convex" = union of convex polygons, "union" = union of any simple polygons,
        "evenodd" = one region with holes.
        """
        h, w = self.shape
        out = np.zeros((h * factor, w * factor), dtype=np.uint8)
        scale = factor / self.texel
        fixed = [np.round(np.stack([(p[:, 0] - self.x0) * scale - 0.5,
                                    (self.y1 - p[:, 1]) * scale - 0.5], 1) * 16).astype(np.int32)
                 for p in polygons]
        if mode == "convex":
            for p in fixed:
                cv2.fillConvexPoly(out, p, 255, cv2.LINE_8, 4)
        elif mode == "union":
            for p in fixed:
                cv2.fillPoly(out, [p], 255, cv2.LINE_8, 4)
        elif fixed:
            cv2.fillPoly(out, fixed, 255, cv2.LINE_8, 4)
        return out

    def measure(self, fine: np.ndarray, factor: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (covered fraction, signed distance in mm; negative inside) of a fine mask."""
        size = (self.shape[1], self.shape[0])
        cover = cv2.resize(fine, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        outside = cv2.distanceTransform(255 - fine, cv2.DIST_L2, 5)
        inside = cv2.distanceTransform(fine, cv2.DIST_L2, 5)
        signed = np.where(fine > 0, 0.5 - inside, outside - 0.5).astype(np.float32)
        signed = cv2.resize(signed, size, interpolation=cv2.INTER_AREA) * (self.texel / factor)
        return cover, signed

    def coverage(self, shape: Shape, factor: int = 3) -> tuple[np.ndarray, np.ndarray]:
        """Return (covered fraction, signed distance in mm; negative inside the shape)."""
        if shape.lines:
            # the rasteriser also fills the pixels under the border, half a fine pixel per side
            trim, quads = self.texel / factor, []
            for (points, width), faces in zip(shape.lines, shape.strips()):
                keep = np.maximum(1.0 - trim / width, 0.1)[:, None]
                left, right = (points + (face - points) * keep for face in faces)
                quads.append(np.stack([right[:-1], right[1:], left[1:], left[:-1]], 1))
            fine = self.fill(np.concatenate(quads), factor, "convex")
        else:  # strands of a stain may cross each other, corrosion outlines never do
            fine = self.fill(shape.rings(), factor, "union" if shape.cls == "stain" else "evenodd")
        return self.measure(fine, factor)

    def nearest_width(self, shape: Shape) -> np.ndarray:
        """Return for every pixel the opening width of the nearest crack point (mm)."""
        h, w = self.shape
        seed = np.full((h, w), 255, dtype=np.uint8)
        value = np.zeros((h, w), dtype=np.float32)
        for p, width in shape.lines:
            d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
            t = np.arange(0, d[-1], 0.5 * self.texel)
            c = ((np.interp(t, d, p[:, 0]) - self.x0) / self.texel).astype(int).clip(0, w - 1)
            r = ((self.y1 - np.interp(t, d, p[:, 1])) / self.texel).astype(int).clip(0, h - 1)
            seed[r, c] = 0
            np.maximum.at(value, (r, c), np.interp(t, d, width).astype(np.float32))
        _, labels = cv2.distanceTransformWithLabels(seed, cv2.DIST_L2, 5,
                                                    labelType=cv2.DIST_LABEL_PIXEL)
        table = np.zeros(int(labels.max()) + 1, dtype=np.float32)
        table[labels[seed == 0]] = value[seed == 0]
        return table[labels]


@dataclass
class Painted:
    """Surface of a patch: sRGB image (float) and slopes of the relief."""

    rgb: np.ndarray
    sx: np.ndarray
    sy: np.ndarray


# --- painting ------------------------------------------------------------------------------------
RUST_RAMP = (
    (-2.4, (38, 27, 22)), (-1.5, (62, 38, 26)), (-0.7, (92, 52, 30)), (0.0, (121, 68, 35)),
    (0.8, (149, 87, 42)), (1.6, (171, 109, 58)), (2.6, (189, 138, 88)),
)
BARE_RAMP = (
    (-2.0, (58, 50, 45)), (-0.8, (80, 66, 55)), (0.2, (101, 84, 69)), (1.1, (116, 82, 57)),
    (2.3, (133, 119, 102)),
)


def _colour(*rgb: float) -> np.ndarray:
    return np.array(rgb, dtype=np.float32)


def _surface_detail(canvas: Canvas, rng: np.random.Generator, base: Painted,
                    fade: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the background with the fine structure that the section texture cannot hold."""
    micro = canvas.noise(rng, 0.8, 7.0, 0.9)
    grain = canvas.noise(rng, 0.0, 1.8, 0.0)
    tone = 1.0 + fade * (0.013 * micro + 0.012 * grain)
    return base.rgb * tone[..., None], fade * (0.007 * micro + 0.0012 * grain)


def _drag(mask: np.ndarray, texel: float, reach_mm: float, down: float) -> np.ndarray:
    """Smear ``mask`` along +-y (``down`` = +1: towards larger theta) with exponential decay."""
    decay = math.exp(-texel / reach_mm)
    out = np.empty_like(mask)
    rows = range(mask.shape[0] - 1, -1, -1) if down > 0 else range(mask.shape[0])
    state = np.zeros(mask.shape[1], dtype=np.float32)
    for r in rows:
        state = np.maximum(state * decay, mask[r])
        out[r] = state
    return out


def _chips(shape: Shape, rng: np.random.Generator) -> list[np.ndarray]:
    """Return angular flakes where the coating broke off along the crack faces."""
    flakes = []
    density = {"hairline": 0.006, "cluster": 0.012}.get(shape.subtype, 0.030)
    for (points, width), (left, right) in zip(shape.lines, shape.strips()):
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        for _ in range(rng.poisson(density * arc[-1] * (0.6 + 0.35 * float(width.mean())))):
            edge = left if rng.random() < 0.5 else right
            at = float(rng.uniform(0.04, 0.96)) * arc[-1]
            local = float(np.interp(at, arc, width))
            size = float(np.clip(np.exp(rng.normal(math.log(2.4 + 1.5 * local), 0.55)), 1.2, 20.0))
            reach = float(np.clip(size * rng.uniform(0.18, 0.55), 0.5, 7.0))
            count = int(rng.integers(4, 7))
            t = np.linspace(at - 0.5 * size, at + 0.5 * size, count).clip(0, arc[-1])
            on = np.stack([np.interp(t, arc, edge[:, k]) for k in range(2)], 1)
            mid = np.stack([np.interp(t, arc, points[:, k]) for k in range(2)], 1)
            out = on - mid
            out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
            lift = np.sin(np.linspace(0.12, math.pi - 0.12, count)) ** 0.6
            lift = reach * lift * rng.uniform(0.55, 1.15, count)
            shift = rng.normal(0, 0.10 * size / count, (count, 1))
            along = np.stack([-out[:, 1], out[:, 0]], 1)
            flakes.append(np.vstack([mid + 0.3 * (on - mid),
                                     (on + out * lift[:, None] + along * shift)[::-1]]))
    return flakes


def paint_crack(canvas: Canvas, base: Painted, shape: Shape, rng: np.random.Generator,
                down: float) -> Painted:
    """Paint a crack: rust film, coating flakes broken off along the faces, dark opening."""
    t = canvas.texel
    cover, dist = canvas.coverage(shape)
    width = canvas.nearest_width(shape)
    fade = canvas.fade(dist, MARGIN_MM["crack"])
    rgb, height = _surface_detail(canvas, rng, base, fade)
    small = canvas.noise(rng, 0.8, 6.0, 0.8)
    mid = canvas.noise(rng, 5.0, 40.0, 1.0)
    streak = canvas.noise(rng, 1.2, 14.0, 0.8, stretch=(9.0, 1.0))
    out = np.maximum(dist, 0.0)
    rust = float(np.clip(rng.normal(0.62, 0.28), 0.08, 1.15))
    if shape.subtype == "hairline":
        rust *= 0.6

    # rust film around the opening, then rust carried down the pipe wall
    reach = 1.0 + 1.3 * width
    film = np.exp(-out / reach) * np.clip(0.55 + 0.45 * mid + 0.15 * small, 0, 1.3)
    source = np.exp(-out / (0.4 + 0.3 * width)) * np.clip(0.20 + 0.70 * mid, 0, 1)
    source = source * np.clip(width / 1.4, 0.18, 1)
    runs = _drag(source.astype(np.float32), t, 6.0 + 8.0 * shape.severity, down)
    runs = cv2.GaussianBlur(runs, (0, 0), 0.7 / t) * np.clip(0.45 + 0.55 * streak, 0, 1)
    stained = 0.45 * _colour(98, 62, 38) + 0.55 * rgb * _colour(0.82, 0.62, 0.46)
    rgb = blend(rgb, stained, fade * np.clip(0.70 * rust * film, 0, 0.75))
    stained = 0.55 * _colour(118, 74, 42) + 0.45 * rgb * _colour(0.90, 0.72, 0.55)
    rgb = blend(rgb, stained, fade * np.clip(0.66 * rust * runs, 0, 0.55))

    # flakes: bare, slightly rusty metal below a coating that stands 0.3-0.45 mm proud
    bare, edge = canvas.measure(canvas.fill(_chips(shape, rng), 3, "union"), 3)
    bare = bare * (1 - cover)
    metal = ramp(0.55 * small + 0.55 * mid + 0.9 * (rust - 0.6), BARE_RAMP)
    rgb = blend(rgb, metal, 0.92 * bare)
    lip = np.exp(-((edge - 0.35 * t) / (1.1 * t)) ** 2) * (edge > 0) * (1 - cover) * (dist > 0)
    rgb = blend(rgb, np.minimum(base.rgb * 1.18 + 9, 235), 0.38 * lip * fade)
    rgb = rgb * (1 - 0.34 * bare * np.exp(np.clip(edge / (1.3 * t), -30, 0)))[..., None]

    # opening: brown at the faces, nearly black inside, partly filled with rust and silt
    inside = np.maximum(-dist, 0) / np.maximum(0.30 * width, 0.05)
    depth = smoothstep(0.0, 1.0, inside)
    filled = smoothstep(1.0, 2.1, mid + 0.5 * small) * (0.30 + 0.30 * rust)
    dark = ramp(depth + 0.10 * small, ((0.0, (33, 26, 21)), (0.35, (16, 13, 12)), (1.0, (6, 6, 7))))
    dark = blend(dark, _colour(58, 40, 28), np.clip(filled, 0, 0.55))
    rgb = rgb * (1 - 0.40 * np.exp(-out / (0.22 + 0.15 * width)) * fade)[..., None]
    rgb = blend(rgb, dark, cover)

    # relief in mm
    coat = 0.30 + 0.15 * shape.severity
    height = height - bare * (coat - 0.06 * small) + 0.04 * lip
    height = height - np.minimum(0.55 * width + 0.25, 1.5) * cover * (1 - 0.6 * filled)
    dx, dy = tex.slopes(height, canvas.pitch, wrap=False)
    return Painted(rgb, base.sx + np.clip(dx, -2.5, 2.5), base.sy + np.clip(dy, -2.5, 2.5))


def _paint_pits(canvas: Canvas, rgb: np.ndarray, height: np.ndarray, shape: Shape,
                body: np.ndarray, deep: np.ndarray, small: np.ndarray, mid: np.ndarray,
                grain: np.ndarray, fade: np.ndarray):
    """Paint pits: a rust collar and a dark hole each."""
    t = canvas.texel
    radius = np.full(canvas.shape, 9.0, dtype=np.float32)
    for (ring,) in shape.islands:
        (cx, cy), r = ring.mean(0), math.sqrt(abs(ring_area(ring)) / math.pi)
        reach = int((r + 3) / t) + 2
        c, w = int((cx - canvas.x0) / t), int((canvas.y1 - cy) / t)
        win = (slice(max(w - reach, 0), w + reach + 1), slice(max(c - reach, 0), c + reach + 1))
        d = np.hypot(canvas.x[None, win[1]] - cx, canvas.y[win[0], None] - cy) / r
        radius[win] = np.minimum(radius[win], d)
    q = radius + 0.10 * small + 0.06 * grain
    rust = ramp(1.2 - 2.4 * (1.05 - q) + 0.45 * mid + 0.35 * small + 0.25 * grain, RUST_RAMP)
    hole = smoothstep(0.72, 0.42, q) * (0.55 + 0.45 * shape.severity)
    rgb = blend(rgb, blend(rust, _colour(24, 18, 16), 0.9 * hole), 0.95 * body)
    size = cv2.GaussianBlur(cv2.dilate((deep * (body > 0.5)).astype(np.float32),
                                       np.ones((3, 3), np.uint8)), (0, 0), 1.0)
    height = height + body * (0.05 * small + 0.12) - np.minimum(1.1 * size, 1.6) * hole
    return rgb, height + 0.10 * np.exp(-(((q - 1.0) / 0.14) ** 2)) * fade


def _paint_rust(canvas: Canvas, rgb: np.ndarray, height: np.ndarray, shape: Shape,
                rng: np.random.Generator, body: np.ndarray, ragged: np.ndarray, small: np.ndarray,
                mid: np.ndarray, grain: np.ndarray, fade: np.ndarray, base: Painted):
    """Paint an area of corroded metal: layered rust, nodules, black zones, pits, held flakes."""
    t, size = canvas.texel, max(shape.length_mm, 20.0)
    deep = np.maximum(-ragged, 0.0)
    large = canvas.noise(rng, 30.0, max(1.2 * size, 60.0), 1.2)
    strength = (0.55 + 0.45 * shape.severity) * (0.55 if shape.subtype == "general" else 1.0)
    inner = 1.0 - np.exp(-deep / (3.0 + 0.045 * size))
    # nodules: soft cellular bumps, each with its own tone
    cells = np.full(canvas.shape, 255, dtype=np.uint8)
    count = int(np.clip(canvas.extent[0] * canvas.extent[1] / (9.0 + 0.05 * size) ** 2, 12, 5000))
    cells[rng.integers(0, canvas.shape[0], count), rng.integers(0, canvas.shape[1], count)] = 0
    d, labels = cv2.distanceTransformWithLabels(cells, cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    table = rng.standard_normal(int(labels.max()) + 1).astype(np.float32)
    tone = cv2.GaussianBlur(table[labels], (0, 0), 0.9 / t)
    bump = np.exp(-((d * t) / (2.2 + 0.012 * size)) ** 2) * smoothstep(0.1, 1.2, tone)
    layers = (0.75 * mid + 0.55 * large + 0.42 * small + 0.30 * grain + 0.35 * tone
              - 1.15 * strength * inner + 0.50 + 0.6 * bump)
    rust = ramp(1.05 * layers, RUST_RAMP)
    black = smoothstep(0.8, 1.9, -0.7 * mid - 0.6 * large + 0.3 * small) * inner * strength
    rust = blend(rust, _colour(33, 30, 30), 0.72 * black)
    pale = smoothstep(1.3, 2.4, 0.8 * mid - 0.5 * large + 0.5 * small)
    rust = blend(rust, _colour(172, 150, 120), 0.40 * pale)
    pit = smoothstep(1.55, 2.2, canvas.noise(rng, 2.0, 11.0, 0.6)) * smoothstep(0.8, 3.0, deep)
    rust = rust * (1 - 0.62 * pit)[..., None]
    opacity = body * 0.97
    if shape.subtype == "general":  # superficial: the coating still shines through
        opacity = body * np.clip(0.80 + 0.16 * mid + 0.12 * small, 0.35, 0.97)
    rgb = blend(rgb, rust, opacity)
    # flakes of coating that still hold inside the area
    flake = (smoothstep(1.25, 1.45, 0.75 * small + 0.65 * mid) * body
             * np.exp(-deep / (4 + 0.05 * size)))
    rgb = blend(rgb, base.rgb * 0.92, 0.85 * flake)
    # broken coating edge: light lip outside, contact shadow inside
    lip = (np.exp(-((ragged - 0.5 * t) / max(0.35, 1.1 * t)) ** 2) * (ragged > 0)
           * np.clip(0.6 + 0.5 * small, 0, 1))
    rgb = blend(rgb, np.minimum(base.rgb * 1.18 + 12, 235), 0.40 * lip * fade)
    rgb = rgb * (1 - 0.45 * body * np.exp(-deep / max(0.55, 1.2 * t)) * (1 - flake))[..., None]
    height = (height - 0.36 * body * (1 - flake) + 0.05 * lip * fade - 0.75 * pit * body
              + body * (0.16 * mid + 0.13 * small + 0.03 * grain) + 0.85 * bump * body * inner)
    return rgb, height


def paint_corrosion(canvas: Canvas, base: Painted, shape: Shape, rng: np.random.Generator,
                    down: float) -> Painted:
    """Paint corroded metal and the thin rust film on the coating around it."""
    t = canvas.texel
    _, dist = canvas.coverage(shape, 2)
    fade = canvas.fade(dist, MARGIN_MM["corrosion"])
    rgb, height = _surface_detail(canvas, rng, base, fade)
    size, pits = max(shape.length_mm, 20.0), shape.subtype == "pitting"
    grain = canvas.noise(rng, 0.0, 2.2, 0.1)
    small = canvas.noise(rng, 1.5, 9.0, 0.8)
    mid = canvas.noise(rng, 7.0, 45.0, 1.1)
    streak = canvas.noise(rng, 2.0, 22.0, 0.9, stretch=(8.0, 1.0))
    # the painted border wanders a little around the label outline, like a real broken edge
    amplitude = float(np.clip(0.16 + 0.0028 * size, 0.2, 1.1)) if not pits else 0.12
    ragged = dist + amplitude * np.clip(0.75 * small + 0.35 * grain, -2, 2)
    body = smoothstep(0.75 * t, -0.75 * t, ragged)
    out = np.maximum(ragged, 0.0)

    reach = 2.0 if pits else min(3.0 + 0.02 * size, 8.0)
    film = np.exp(-out / reach) * np.clip(0.55 + 0.35 * mid + 0.2 * small, 0, 1.1)
    source = np.exp(-out / 1.2) * np.clip(0.15 + 0.5 * mid, 0, 1)
    runs = _drag(source.astype(np.float32), t, 7.0 + 8.0 * shape.severity, down)
    runs = cv2.GaussianBlur(runs, (0, 0), 1.0 / t) * np.clip(0.5 + 0.5 * streak, 0, 1)
    rgb = blend(rgb, _colour(141, 96, 55), fade * np.clip(0.42 * film, 0, 0.5))
    rgb = blend(rgb, _colour(133, 84, 45), fade * np.clip(0.45 * runs, 0, 0.5))
    if pits:
        rgb, height = _paint_pits(canvas, rgb, height, shape, body, np.maximum(-ragged, 0.0),
                                  small, mid, grain, fade)
    else:
        rgb, height = _paint_rust(canvas, rgb, height, shape, rng, body, ragged, small, mid, grain,
                                  fade, base)
    dx, dy = tex.slopes(height, canvas.pitch, wrap=False)
    return Painted(rgb, base.sx + np.clip(dx, -2.0, 2.0), base.sy + np.clip(dy, -2.0, 2.0))


def paint_stain(canvas: Canvas, base: Painted, shape: Shape, rng: np.random.Generator,
                down: float) -> Painted:
    """Paint a harmless mark: soft edges, no opening, no bare metal."""
    _, dist = canvas.coverage(shape, 1)
    fade = canvas.fade(dist, MARGIN_MM["stain"])
    rgb, height = _surface_detail(canvas, rng, base, fade)
    small = canvas.noise(rng, 1.5, 9.0, 0.8)
    mid = canvas.noise(rng, 8.0, 60.0, 1.1)
    streak = canvas.noise(rng, 2.5, 26.0, 0.9, stretch=(9.0, 1.0))
    soft = {"algae": 10.0, "sediment": 11.0, "dark_smear": 9.0, "rub_mark": 0.9}[shape.subtype]
    mask = smoothstep(0.55 * soft, -soft, dist + soft * (0.32 * mid + 0.14 * small))
    if shape.subtype == "algae":
        runs = _drag(mask.astype(np.float32), canvas.texel, 14.0, down)
        mask = np.maximum(mask, 0.7 * runs) * np.clip(0.62 + 0.42 * streak + 0.12 * small, 0, 1.1)
        mask = np.clip(mask, 0, 1)
        colour = ramp(0.7 * mid + 0.5 * small, ((-2, (34, 42, 28)), (0, (56, 66, 40)),
                                                (2, (86, 92, 56))))
        alpha, relief = 0.78 * mask, 0.12 * mask * (1 + 0.5 * small)
    elif shape.subtype == "sediment":
        colour = tex.SILT * (1 + 0.04 * small + 0.03 * mid)[..., None]
        alpha, relief = np.clip(0.80 * mask, 0, 0.9), 0.30 * mask + 0.02 * small * mask
    elif shape.subtype == "dark_smear":
        mask = np.clip(mask * (0.86 + 0.10 * small + 0.16 * mid), 0, 1)
        colour = ramp(small, ((-2, (32, 33, 33)), (0, (46, 46, 44)), (2, (62, 60, 56))))
        alpha, relief = 0.70 * mask, 0.03 * mask
    else:  # rub_mark: a dark cable or anchor-line mark, a hard negative for cracks
        mask = np.clip(mask * (0.70 + 0.30 * small + 0.30 * mid), 0, 1)
        colour = np.minimum(base.rgb * 0.50, 84.0)
        alpha, relief = 0.66 * mask, -0.03 * mask
    alpha = (alpha * fade).astype(np.float32)
    rgb = blend(rgb, colour.astype(np.float32), alpha)
    dx, dy = tex.slopes(height + relief * fade, canvas.pitch, wrap=False)
    keep = 1 - 0.4 * alpha
    return Painted(rgb, base.sx * keep + dx, base.sy * keep + dy)


PAINTERS = {"crack": paint_crack, "corrosion": paint_corrosion, "stain": paint_stain}


def make_shape(cls: str, subtype: str, rng: np.random.Generator) -> Shape:
    """Create a random shape of the given class and subtype."""
    return make_crack(subtype, rng) if cls == "crack" else make_area(cls, subtype, rng)


def texel_for(shape: Shape, limits: tuple[float, float], max_px: int) -> float:
    """Return the texel size (mm) of the patch texture.

    Cracks: the preferred size, but at least 3 texels across the narrowest nominal opening.
    Areas: the preferred size up to 150 mm length, up to 1.6 times coarser from 300 mm on, and
    coarser still when the defect would not fit ``max_px``.  Stains have soft edges and use coarse
    texels.
    """
    fine, coarse = limits
    if shape.cls == "crack":
        return float(min(coarse, shape.narrowest_mm / 3.0))
    x0, y0, x1, y1 = shape.bounds()
    margin = 2 * MARGIN_MM[shape.cls]
    needed = max(x1 - x0 + margin, y1 - y0 + margin) / (max_px - 40)
    wanted = np.interp(shape.length_mm, (50, 80, 150, 300), (fine, coarse, coarse, 1.6 * coarse))
    if shape.cls == "stain":
        wanted = 1.5 * coarse  # soft edges need no fine texels
    return float(max(wanted, needed))


# --- patch layout and label mesh -----------------------------------------------------------------
GUTTER_PX = 12  # copied border around every texture cell, protects the first mipmap levels
CELL_PX = 152  # inner size of a cell when a long crack is spread over several cells
FACET_MM = 14.0  # largest triangle size around the pipe (chord error 0.1 mm at R = 0.25 m)


class LayoutError(ValueError):
    """The defect does not fit into one texture of the allowed size."""


@dataclass(frozen=True)
class Cell:
    """A rectangle of the canvas (inner pixels) and the place of its copy in the texture."""

    column: int
    row: int
    width: int
    height: int
    at_x: int
    at_y: int


class PatchLayout:
    """Maps the painted canvas of one defect to one texture and one patch mesh.

    A compact defect uses one rectangle.  A long crack is spread over several rectangles that
    follow the crack; they are packed into one texture, so each defect needs one look, one patch
    entity and one label entity.
    """

    def __init__(self, shape: Shape, texel: float, max_px: int) -> None:
        self.shape = shape
        margin, g = MARGIN_MM[shape.cls], GUTTER_PX
        x0, y0, x1, y1 = shape.bounds()
        width, height = ((int(math.ceil((b - a + 2 * margin) / texel)) + 3) // 4 * 4
                         for a, b in ((x0, x1), (y0, y1)))
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        self.canvas = Canvas((cx - 0.5 * width * texel, cy - 0.5 * height * texel,
                              cx + 0.5 * width * texel, cy + 0.5 * height * texel), texel, g)
        width, height = self.canvas.inner
        # visible rectangle in millimetres
        self.x0 = self.canvas.x0 + g * texel
        self.y1 = self.canvas.y1 - g * texel
        spread = shape.cls == "crack" and (max(width, height) + 2 * g > max_px
                                           or width * height > 330_000)
        if not spread:
            if max(width, height) + 2 * g > max_px:
                raise LayoutError(f"{width} x {height} px does not fit {max_px} px")
            self.size = (width + 2 * g, height + 2 * g)
            self.cells = [Cell(0, 0, width, height, g, g)]
            return
        distance = self.canvas.coverage(shape, 1)[1][g:g + height, g:g + width]
        columns, rows = (np.round(np.linspace(0, n, max(1, math.ceil(n / CELL_PX)) + 1) / 4
                                  ).astype(int) * 4 for n in (width, height))
        used = [(c0, r0, c1 - c0, r1 - r0) for r0, r1 in zip(rows[:-1], rows[1:])
                for c0, c1 in zip(columns[:-1], columns[1:])
                if distance[r0:r1, c0:c1].min() < margin]
        cw, ch = max(c[2] for c in used) + 2 * g, max(c[3] for c in used) + 2 * g
        best = None
        for across in range(1, max_px // cw + 1):
            down = math.ceil(len(used) / across)
            if down * ch <= max_px and (best is None or across * cw * down * ch < best[0]):
                best = (across * cw * down * ch, across, down)
        if best is None:
            raise LayoutError(f"{len(used)} cells of {cw} x {ch} px do not fit {max_px} px")
        self.size = (best[1] * cw, best[2] * ch)
        self.cells = [Cell(*c, (k % best[1]) * cw + g, (k // best[1]) * ch + g)
                      for k, c in enumerate(used)]

    def texture(self, image: np.ndarray, empty: Sequence[int]) -> np.ndarray:
        """Copy the canvas image (H x W x 3) into the texture layout."""
        if len(self.cells) == 1:
            return image
        out = np.empty((self.size[1], self.size[0], 3), dtype=image.dtype)
        out[:] = np.asarray(empty, dtype=image.dtype)
        g = GUTTER_PX
        for c in self.cells:
            out[c.at_y - g:c.at_y + c.height + g, c.at_x - g:c.at_x + c.width + g] = \
                image[c.row:c.row + c.height + 2 * g, c.column:c.column + c.width + 2 * g]
        return out

    def rectangle(self, cell: Cell) -> tuple[float, float, float, float]:
        """Return x0, y0, x1, y1 (mm) of a cell."""
        t = self.canvas.texel
        return (self.x0 + cell.column * t, self.y1 - (cell.row + cell.height) * t,
                self.x0 + (cell.column + cell.width) * t, self.y1 - cell.row * t)

    def uv(self, cell: Cell, points: np.ndarray) -> np.ndarray:
        """Return texture coordinates of local points (mm) that lie in ``cell``."""
        t = self.canvas.texel
        px = (points[:, 0] - self.x0) / t - cell.column + cell.at_x
        py = (self.y1 - points[:, 1]) / t - cell.row + cell.at_y
        return np.stack([px / self.size[0], 1.0 - py / self.size[1]], 1)

    def bounds(self) -> tuple[float, float, float, float]:
        """Return the visible extent of the patch (mm)."""
        r = np.array([self.rectangle(c) for c in self.cells])
        return (*r[:, :2].min(0).tolist(), *r[:, 2:].max(0).tolist())

    def patch(self, breaks: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (points mm, uv, faces) of the patch; ``breaks`` = x of the pipe rings (mm)."""
        points, uvs, faces, offset = [], [], [], 0
        for cell in self.cells:
            x0, y0, x1, y1 = self.rectangle(cell)
            x = np.array([x0] + [b for b in breaks if x0 + 0.5 < b < x1 - 0.5] + [x1])
            y = np.linspace(y0, y1, max(1, math.ceil((y1 - y0) / FACET_MM)) + 1)
            gx, gy = np.meshgrid(x, y, indexing="ij")
            p = np.stack([gx.ravel(), gy.ravel()], 1)
            points.append(p)
            uvs.append(self.uv(cell, p))
            a = np.arange(len(p)).reshape(len(x), len(y)) + offset
            quads = np.stack([a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]], -1).reshape(-1, 4)
            faces += [quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]
            offset += len(p)
        return np.vstack(points), np.vstack(uvs), np.vstack(faces)

    def label(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (points mm, uv, faces) that cover exactly the vector shape."""
        if self.shape.lines:
            polygons = self.shape.quads()
        else:
            xy, triangles = triangulate(self.shape.rings(), 34.0, FACET_MM)
            polygons = xy[triangles]
        corners, uvs = [], []

        def emit(cell: Cell, block: np.ndarray) -> None:
            for k in range(1, block.shape[1] - 1):
                tri = block[:, [0, k, k + 1]].reshape(-1, 2)
                corners.append(tri)
                uvs.append(self.uv(cell, tri))

        low, high = polygons.min(1), polygons.max(1)
        rest = np.ones(len(polygons), dtype=bool)
        boxes = [self.rectangle(c) for c in self.cells]
        for cell, (x0, y0, x1, y1) in zip(self.cells, boxes):
            inside = (low >= (x0, y0)).all(1) & (high <= (x1, y1)).all(1) & rest
            if inside.any():
                emit(cell, polygons[inside])
                rest &= ~inside
        for i in np.flatnonzero(rest):
            for cell, box in zip(self.cells, boxes):
                if (high[i] <= box[:2]).any() or (low[i] >= box[2:]).any():
                    continue
                piece = clip_polygon(polygons[i], box)
                if len(piece) >= 3:
                    emit(cell, piece[None])
        points, uv = np.vstack(corners), np.vstack(uvs)
        key = np.round(np.hstack([points * 1e4, uv * 1e7])).astype(np.int64)
        _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
        faces = inverse.reshape(-1, 3)
        faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2])
                      & (faces[:, 0] != faces[:, 2])]
        return points[first], uv[first], faces


def clip_polygon(polygon: np.ndarray, box: Sequence[float]) -> np.ndarray:
    """Clip a convex polygon to the rectangle x0, y0, x1, y1 (Sutherland-Hodgman)."""
    points = [tuple(p) for p in polygon.tolist()]
    for axis, limit, sign in ((0, box[0], 1), (1, box[1], 1), (0, box[2], -1), (1, box[3], -1)):
        out = []
        for k, p in enumerate(points):
            q = points[k - 1]
            dp, dq = sign * (p[axis] - limit), sign * (q[axis] - limit)
            if (dp >= 0) != (dq >= 0):
                w = dq / (dq - dp)
                out.append((q[0] + w * (p[0] - q[0]), q[1] + w * (p[1] - q[1])))
            if dp >= 0:
                out.append(p)
        points = out
        if len(points) < 3:
            return np.zeros((0, 2))
    return np.array(points)


def inside_rings(points: np.ndarray, rings: Sequence[np.ndarray]) -> np.ndarray:
    """Return for every point whether it is inside the region bounded by ``rings`` (even-odd)."""
    a = np.vstack(rings)
    b = np.vstack([np.roll(r, -1, axis=0) for r in rings])
    result = np.zeros(len(points), dtype=bool)
    for k in range(0, len(points), 512):
        x, y = points[k:k + 512, 0:1], points[k:k + 512, 1:2]
        cross = (a[:, 1] > y) != (b[:, 1] > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            at = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
        result[k:k + 512] = ((x < at) & cross).sum(1) % 2 == 1
    return result


def triangulate(rings: Sequence[np.ndarray], dx: float, dy: float
                ) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate closed rings (outlines and holes) with triangles of at most about dx x dy mm.

    Constrained Delaunay by refinement: outline edges that are missing in the Delaunay mesh are
    split in the middle until every edge is present, then the triangles inside are kept.
    """
    scale = np.array([dy / dx, 1.0])  # equal spacing in both directions after scaling
    points, edges = [], []
    for ring in rings:
        first = len(points)
        for p, q in zip(ring, np.roll(ring, -1, axis=0)):
            parts = max(1, int(math.ceil(np.abs((q - p) * scale).max() / dy - 1e-9)))
            points += [tuple(p + (q - p) * k / parts) for k in range(parts)]
        count = len(points) - first
        edges += [(first + k, first + (k + 1) % count) for k in range(count)]
    border = np.array(points) * scale
    low, high = border.min(0), border.max(0)
    gx, gy = np.meshgrid(np.arange(low[0] + 0.5 * dy, high[0], dy),
                         np.arange(low[1] + 0.5 * dy, high[1], dy))
    gx = gx + 0.5 * dy * (np.arange(gx.shape[0]) % 2)[:, None]
    interior = np.stack([gx.ravel(), gy.ravel()], 1)
    scaled = [r * scale for r in rings]
    if len(interior):
        interior = interior[inside_rings(interior, scaled)]
    if len(interior):
        a, b = border[[e[0] for e in edges]], border[[e[1] for e in edges]]
        away = np.full(len(interior), np.inf)
        for p, q in zip(a, b):
            w = np.clip(((interior - p) @ (q - p)) / max(float((q - p) @ (q - p)), 1e-12), 0, 1)
            away = np.minimum(away, np.linalg.norm(interior - p - w[:, None] * (q - p), axis=1))
        interior = interior[away > 0.42 * dy]
    fixed = border.tolist()
    for _ in range(12):
        cloud = np.vstack([np.array(fixed), interior])
        faces = objio.delaunay(cloud)
        have = set()
        for i, j, k in faces.tolist():
            have.update(((i, j), (j, k), (k, i), (j, i), (k, j), (i, k)))
        missing = [n for n, e in enumerate(edges) if e not in have]
        if not missing:
            break
        for n in missing:
            i, j = edges[n]
            fixed.append([0.5 * (fixed[i][0] + fixed[j][0]), 0.5 * (fixed[i][1] + fixed[j][1])])
            edges[n] = (i, len(fixed) - 1)
            edges.append((len(fixed) - 1, j))
    keep = inside_rings(cloud[faces].mean(1), scaled)
    return cloud / scale, faces[keep]
