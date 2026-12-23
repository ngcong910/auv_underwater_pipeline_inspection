"""Seabed around the pipeline: relief, burial of the pipe, triangle mesh, tiles, clutter.

The seabed is one watertight height field that is cut into tiles afterwards, so neighbouring tiles
share exactly the same border vertices.  It has two parts:

* a ribbon along the pipe (|lateral offset| <= 2 m) with grid lines that follow the pipe, therefore
  the line where sand meets pipe is smooth;
* a Delaunay mesh of points that get sparser with distance, up to a far skirt that hides the edge
  of the world.

The sand level next to the pipe follows a buried-fraction profile ``b(s)``.  For a fraction ``b`` of
the circumference the contact lies ``R * cos(pi * b)`` below the axis (0.177 m for 25 %).  The real
burial is measured afterwards on the triangles, see :func:`measure_burial`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from . import objio
from .centerline import Axis, PathIndex, PipeSurface
from .objio import Mesh
from .pipe_textures import blend, encode_normal, noise, slopes, smoothstep, to_uint8

HALF_RIBBON = 2.0  # m, half width of the ribbon mesh


class Waves:
    """Smooth random field: a sum of plane waves with unit variance times ``rms``."""

    def __init__(self, rng: np.random.Generator, wavelength: Sequence[float], rms: float,
                 count: int = 28, slope: float = 0.8) -> None:
        lam = np.exp(rng.uniform(math.log(wavelength[0]), math.log(wavelength[1]), count))
        direction = rng.uniform(0, 2 * math.pi, count)
        self.kx = 2 * math.pi / lam * np.cos(direction)
        self.ky = 2 * math.pi / lam * np.sin(direction)
        self.phase = rng.uniform(0, 2 * math.pi, count)
        amplitude = (lam / wavelength[1]) ** slope * rng.uniform(0.6, 1.4, count)
        self.amplitude = amplitude * rms / math.sqrt(0.5 * float((amplitude ** 2).sum()))

    def __call__(self, x: np.ndarray, y: np.ndarray | float = 0.0) -> np.ndarray:
        """Evaluate the field at positions in metres."""
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        out = np.zeros(x.shape)
        for a, kx, ky, p in zip(self.amplitude, self.kx, self.ky, self.phase):
            out += a * np.sin(kx * x + ky * y + p)
        return out


@dataclass(frozen=True)
class SeabedSettings:
    """Numbers of the ``seabed`` block of a preset (metres)."""

    depth: float
    relief_rms: float  # large, gentle relief that the pipe follows
    relief_wavelength: tuple[float, float]
    texture_rms: float = 0.016  # bedforms the pipe does not follow
    step: float = 0.25  # grid along the pipe
    corridor: float = 15.0  # half width with regular tiles
    outer_step: float = 0.55  # point spacing just outside the ribbon
    tile_length: float = 25.0
    far: float = 150.0  # half width of the skirt
    extension: float = 5.0  # ribbon beyond both pipe ends


class Terrain:
    """Relief without the pipe: large waves (followed by the pipe) plus smaller bedforms."""

    def __init__(self, settings: SeabedSettings, rng: np.random.Generator) -> None:
        self.settings = settings
        self.large = Waves(rng, settings.relief_wavelength, settings.relief_rms, 18, 1.0)
        self.small = Waves(rng, (0.9, 7.0), settings.texture_rms, 40, 0.7)

    def base(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Return the depth (m, positive down) of the smooth relief."""
        return self.settings.depth - self.large(x, y)

    def depth(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Return the depth including the smaller bedforms."""
        return self.base(x, y) - self.small(x, y)


class Burial:
    """Buried fraction of the pipe circumference along the line.

    The fraction wanders smoothly around ``nominal`` inside ``limits``; ``stretches`` (dicts with
    ``s_m``, ``length_m``, ``fraction``) replace it locally.  Left and right side differ a little.
    """

    def __init__(self, rng: np.random.Generator, nominal: float, limits: Sequence[float],
                 wavelength: Sequence[float], stretches: Sequence[dict] = ()) -> None:
        self.nominal, self.limits = nominal, tuple(limits)
        self._main = Waves(rng, wavelength, 1.0, 16, 0.5)
        self._ripple = Waves(rng, (0.7, 3.0), 1.0, 12, 0.3)
        self._skew = Waves(rng, (3.0, 14.0), 1.0, 12, 0.3)
        self._heap = [Waves(rng, (1.5, 9.0), 1.0, 12, 0.3) for _ in range(2)]
        self.stretches = [dict(s) for s in stretches]

    def fraction(self, s: np.ndarray) -> np.ndarray:
        """Return the wanted buried fraction at arc length ``s``."""
        x = np.tanh(0.85 * self._main(s) + 0.16 * self._ripple(s))
        lo, hi = self.limits
        f = self.nominal + np.where(x > 0, (hi - self.nominal) * x, (self.nominal - lo) * x)
        for item in self.stretches:
            w = smoothstep(0.5 * item["length_m"] + 2.0, 0.5 * item["length_m"],
                           np.abs(np.asarray(s) - item["s_m"]))
            f = f + (item["fraction"] - f) * w
        return f

    def half_angles(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the buried half angle (rad, from the bottom) on the left and right side."""
        half = math.pi * self.fraction(s)
        skew = np.clip(0.075 * self._skew(s), -0.16, 0.16)
        return half - skew, half + skew

    def heap(self, s: np.ndarray, side: int) -> np.ndarray:
        """Return the height (m) of the sand heaped against the pipe; negative = scour groove."""
        return 0.006 + 0.012 * np.tanh(self._heap[0 if side < 0 else 1](s))


class Seabed:
    """Depth of the finished seabed at any point."""

    def __init__(self, terrain: Terrain, burial: Burial, axis: Axis, radius: float) -> None:
        self.terrain, self.burial, self.axis, self.radius = terrain, burial, axis, radius

    def depth(self, x: np.ndarray, y: np.ndarray, s: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Return the depth at plan position (x, y) = pipe coordinates (s, lateral offset d)."""
        away = np.abs(d)
        ambient = self.terrain.depth(x, y)
        near = away < HALF_RIBBON
        if not near.any():
            return ambient
        s, d, away = np.broadcast_arrays(s, d, away)
        out = np.array(ambient, dtype=float)
        s, d, away = s[near], d[near], away[near]
        axis_z = self.axis.frame(s)[0][:, 2]
        left, right = self.burial.half_angles(s)
        level = {}
        for side, half in ((-1, left), (1, right)):
            level[side] = (self.radius * np.cos(half), self.radius * np.sin(half))
        # below the pipe: straight line between the two contacts
        contact = np.where(d < 0, level[-1][0], level[1][0])
        width = np.where(d < 0, level[-1][1], level[1][1])
        t = np.clip(0.5 + 0.5 * d / np.maximum(width, 1e-6), 0, 1)
        under = level[-1][0] + t * (level[1][0] - level[-1][0])
        heap = np.where(d < 0, self.burial.heap(s, -1), self.burial.heap(s, 1))
        reach = np.maximum(away - width, 0.0)
        beside = contact + heap * (1.0 - np.exp(-reach / 0.09))
        local = axis_z + np.where(away < width, under, beside)
        blend = smoothstep(0.30, 1.85, away)
        end = np.maximum(-s, s - self.axis.length)  # beyond the pipe ends the relief takes over
        blend = np.maximum(blend, smoothstep(0.15, 1.3, end))
        small = 0.45 * self.terrain.small(x[near], y[near]) * smoothstep(0.18, 0.5, away)
        out[near] = (1 - blend) * (local - (1 - blend) * small) + blend * ambient[near]
        return out


# --- mesh ----------------------------------------------------------------------------------------
def _remove_ribbon(faces: np.ndarray, loop: np.ndarray, inside_seed: np.ndarray) -> np.ndarray:
    """Drop the triangles enclosed by the ribbon border ``loop`` (closed list of vertex numbers)."""
    border = {frozenset(e) for e in zip(loop.tolist(), np.roll(loop, -1).tolist())}
    edges: dict[frozenset, list[int]] = {}
    for t, (a, b, c) in enumerate(faces.tolist()):
        for e in (frozenset((a, b)), frozenset((b, c)), frozenset((c, a))):
            edges.setdefault(e, []).append(t)
    missing = [e for e in border if e not in edges]
    if missing:
        raise RuntimeError(f"{len(missing)} ribbon border edges are missing in the triangulation")
    neighbour: list[list[int]] = [[] for _ in range(len(faces))]
    for e, owners in edges.items():
        if len(owners) == 2 and e not in border:
            neighbour[owners[0]].append(owners[1])
            neighbour[owners[1]].append(owners[0])
    drop = np.zeros(len(faces), dtype=bool)
    stack = np.flatnonzero(inside_seed).tolist()
    drop[stack] = True
    while stack:
        for k in neighbour[stack.pop()]:
            if not drop[k]:
                drop[k] = True
                stack.append(k)
    return faces[~drop]


def ribbon_columns(step: float) -> tuple[list[float], list[float]]:
    """Return lateral grid lines: offsets from the contact line and absolute distances (m)."""
    if step <= 0.21:  # fine preset
        return ([-0.020, 0.022, 0.070, 0.135],
                [0.46, 0.60, 0.78, 1.00, 1.25, 1.50, 1.75, HALF_RIBBON])
    return [-0.020, 0.040, 0.130], [0.52, 0.76, 1.05, 1.35, 1.68, HALF_RIBBON]


@dataclass
class SeabedMesh:
    """Vertices (world NED), triangles that face up, normals and pipe coordinates (s, d)."""

    v: np.ndarray
    f: np.ndarray
    n: np.ndarray
    s: np.ndarray
    d: np.ndarray
    rows: int
    columns: int


def build_mesh(seabed: Seabed, settings: SeabedSettings, surface: PipeSurface,
               rng: np.random.Generator) -> SeabedMesh:
    """Build the complete seabed height field."""
    axis, length = seabed.axis, surface.length
    ext = settings.extension
    count = int(math.ceil((length + 2 * ext) / settings.step))
    s_rows = np.linspace(-ext, length + ext, count + 1)
    centre, _, _, right = axis.frame(s_rows)
    near, absolute = ribbon_columns(settings.step)
    left_half, right_half = seabed.burial.half_angles(s_rows)
    columns = [-a * np.ones(len(s_rows)) for a in absolute[::-1]]
    columns += [-(seabed.radius * np.sin(left_half) + o) for o in near[::-1]]
    columns += [seabed.radius * np.sin(right_half) + o for o in near]
    columns += [a * np.ones(len(s_rows)) for a in absolute]
    d = np.stack(columns, 1)
    rows, cols = d.shape
    s = np.repeat(s_rows[:, None], cols, 1)
    x = centre[:, 0:1] + d * right[:, 0:1]
    y = centre[:, 1:2] + d * right[:, 1:2]
    ribbon_xy = np.stack([x.ravel(), y.ravel()], 1)
    a = objio.grid_faces(rows, cols)
    ribbon_faces = a[:, [0, 2, 1]]
    grid = np.arange(rows * cols).reshape(rows, cols)
    loop = np.concatenate([grid[:, 0], grid[-1, 1:], grid[-2::-1, -1], grid[0, -2:0:-1]])

    # plan index of the path, extended beyond both ends
    dense = np.linspace(-ext - 1.0, length + ext + 1.0, int((length + 2 * ext + 2) / 0.1) + 1)
    index = PathIndex(axis.frame(dense)[0][:, :2], dense)
    outer = _outer_points(settings, index, dense, length, rng)
    points = np.vstack([ribbon_xy[loop], outer])
    faces = objio.delaunay(points)
    local = np.arange(len(loop))
    centroid = points[faces].mean(1)
    cs, cd = index.project(centroid)
    inside = (np.abs(cd) < 0.6 * HALF_RIBBON) & (cs > 0.0) & (cs < length)
    faces = _remove_ribbon(faces, local, inside)

    remap = np.concatenate([loop, rows * cols + np.arange(len(outer))])
    all_xy = np.vstack([ribbon_xy, outer])
    all_faces = np.vstack([ribbon_faces, remap[faces]])
    so, do = index.project(outer)
    all_s, all_d = np.concatenate([s.ravel(), so]), np.concatenate([d.ravel(), do])
    z = seabed.depth(all_xy[:, 0], all_xy[:, 1], all_s, all_d)
    v = np.column_stack([all_xy, z])
    # "from above" means against +z: the front side of a triangle is clockwise in x-y (NED)
    p, q, r = (v[all_faces[:, k]] for k in range(3))
    up = np.cross(q - p, r - p)[:, 2]
    all_faces[up > 0] = all_faces[up > 0][:, [0, 2, 1]]
    return SeabedMesh(v, all_faces, objio.smooth_normals(v, all_faces), all_s, all_d, rows, cols)


def _outer_points(settings: SeabedSettings, index: PathIndex, dense: np.ndarray, length: float,
                  rng: np.random.Generator) -> np.ndarray:
    """Return jittered plan points outside the ribbon, sparser with the distance to the pipe."""
    h = settings.outer_step
    corridor = settings.corridor
    bands = [(HALF_RIBBON, 4.2, h), (4.2, 8.5, 2 * h), (8.5, corridor, 4 * h),
             (corridor, corridor + 28.0, 8.0), (corridor + 28.0, settings.far, 45.0)]
    path = index.xy[(dense >= -settings.extension) & (dense <= length + settings.extension)]
    out = []
    for inner, outer, step in bands:
        # lattice cells within reach of the path
        stride = max(1, int(0.5 * step / 0.1))
        cells = np.unique(np.floor(path[::stride] / step).astype(int), axis=0)
        reach = int(math.ceil(outer / step)) + 1
        ox, oy = np.meshgrid(np.arange(-reach, reach + 1), np.arange(-reach, reach + 1))
        keep = np.hypot(ox, oy) <= reach + 1.5
        block = np.stack([ox[keep], oy[keep]], 1)
        lattice = np.zeros((0, 2), dtype=int)
        for k in range(0, len(cells), 200):
            part = (cells[k:k + 200, None, :] + block[None]).reshape(-1, 2)
            lattice = np.unique(np.vstack([lattice, part]), axis=0)
        jitter = rng.uniform(-0.28, 0.28, lattice.shape)
        xy = (lattice + 0.5 + jitter) * step
        s, d = index.project(xy)
        beyond = np.maximum(np.maximum(-s, s - length) - settings.extension, 0)
        distance = np.hypot(np.abs(d), beyond)
        guard = 0.42 * step if inner == HALF_RIBBON else 0.0
        out.append(xy[(distance >= inner + guard) & (distance < outer)])
    return np.vstack(out)


def cut_tiles(mesh: SeabedMesh, settings: SeabedSettings, length: float, tile_m: float
              ) -> list[tuple[str, Mesh]]:
    """Cut the height field into tiles along the pipe plus one far skirt.

    ``tile_m`` is the size of one repeat of the sand texture.  Texture coordinates are world
    coordinates; every tile subtracts whole repeats to keep the numbers small.
    """
    s = mesh.s[mesh.f].mean(1)
    d = np.abs(mesh.d[mesh.f]).min(1)
    count = max(1, int(round(length / settings.tile_length)))
    number = np.clip((s / length * count).astype(int), 0, count - 1)
    number[d > settings.corridor + 1.0] = count
    tiles = []
    for k in range(count + 1):
        faces = mesh.f[number == k]
        if not len(faces):
            continue
        uv = mesh.v[:, :2] / tile_m
        uv = uv - np.floor(uv[np.unique(faces)].min(0))
        part = objio.compact(Mesh(mesh.v, uv, mesh.n, faces))
        tiles.append((f"seabed_{k:04d}" if k < count else "seabed_far", part))
    return tiles


# --- measurement ---------------------------------------------------------------------------------
@dataclass
class BurialMeasurement:
    """Burial measured on triangles: one row per station."""

    s: np.ndarray
    fraction: np.ndarray  # buried share of the circumference
    left_deg: np.ndarray  # |theta| of the contact line, left side
    right_deg: np.ndarray

    def statistics(self) -> dict:
        """Return a summary for the catalogue."""
        f = self.fraction
        return {
            "stations": int(len(f)), "mean": round(float(f.mean()), 4),
            "std": round(float(f.std()), 4), "min": round(float(f.min()), 4),
            "p05": round(float(np.percentile(f, 5)), 4),
            "median": round(float(np.median(f)), 4),
            "p95": round(float(np.percentile(f, 95)), 4), "max": round(float(f.max()), 4),
            "share_between_15_and_35_percent": round(float(((f >= 0.15) & (f <= 0.35)).mean()), 4),
        }

    def contact_deg(self, s0: float, s1: float) -> tuple[float, float]:
        """Return the smallest contact angles (left, right) between two stations."""
        pick = (self.s >= s0 - 0.3) & (self.s <= s1 + 0.3)
        return float(self.left_deg[pick].min()), float(self.right_deg[pick].min())


def measure_burial(triangles: np.ndarray, surface: PipeSurface, stations: np.ndarray,
                   samples: int = 1440) -> BurialMeasurement:
    """Cut seabed triangles (K x 3 x 3, world) with planes across the pipe and measure the burial.

    A point of the pipe circumference counts as buried when the sand is above it.
    """
    radius = surface.radius
    c, t, u, n = surface.frame(stations)
    t = t / np.linalg.norm(t, axis=1, keepdims=True)
    theta = (np.arange(samples) + 0.5) * (2 * math.pi / samples) - math.pi
    across, height = radius * np.sin(theta), radius * np.cos(theta)
    middle, size = triangles.mean(1), np.ptp(triangles, axis=1).max(1)
    index = PathIndex(c[:, :2], stations, 4)
    along, lateral = index.project(middle[:, :2])
    near = np.abs(lateral) < 1.0 + size
    triangles, along, size = triangles[near], along[near], size[near]
    order = np.argsort(along)
    triangles, along, size = triangles[order], along[order], size[order]
    reach = float(size.max()) + 0.05
    fraction, left, right = (np.empty(len(stations)) for _ in range(3))
    for k, s in enumerate(stations):
        lo, hi = np.searchsorted(along, [s - reach, s + reach])
        rel = triangles[lo:hi] - c[k]
        q = rel @ t[k]
        pick = (q.min(1) <= 0) & (q.max(1) >= 0)
        rel, q = rel[pick], q[pick]
        px, ph = [], []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            cross = (q[:, i] <= 0) != (q[:, j] <= 0)
            w = q[cross, i] / (q[cross, i] - q[cross, j])
            p = rel[cross, i] + w[:, None] * (rel[cross, j] - rel[cross, i])
            px.append(p @ n[k])
            ph.append(p @ u[k])
        px, ph = np.concatenate(px), np.concatenate(ph)
        order = np.argsort(px, kind="stable")
        if not len(px) or px.min() > -radius or px.max() < radius:
            fraction[k], left[k], right[k] = 0.0, 180.0, 180.0  # no sand below the pipe here
            continue
        buried = np.interp(across, px[order], ph[order]) >= height
        fraction[k] = buried.mean()
        side = np.degrees(np.abs(theta))
        left[k] = side[buried & (theta < 0)].min(initial=180.0)
        right[k] = side[buried & (theta >= 0)].min(initial=180.0)
    return BurialMeasurement(np.asarray(stations), fraction, left, right)


# --- textures ------------------------------------------------------------------------------------
def sand_texture(seed: int, size: int, tile_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """Return a tileable sand (albedo, normal): grains, shell fragments, low asymmetric ripples."""
    rng = np.random.default_rng(seed)
    shape, extent, pitch = (size, size), (tile_mm, tile_mm), (tile_mm / size,) * 2
    grain = noise(shape, extent, rng, (2.2 * pitch[0], 5.0), 0.0)
    small = noise(shape, extent, rng, (6.0, 40.0), 0.9)
    mid = noise(shape, extent, rng, (50.0, 300.0), 1.2)
    warp = noise(shape, extent, rng, (0.22 * tile_mm, 0.9 * tile_mm), 1.6)
    y, x = np.meshgrid(np.arange(size) / size, np.arange(size) / size, indexing="ij")
    kx, ky = 15, 5  # whole waves per tile: about 150 mm apart, oblique to the grid
    phase = 2 * math.pi * (kx * x + ky * y) + 1.7 * warp + 0.35 * mid
    crest = 0.5 + 0.5 * np.sin(phase + 0.55 * np.sin(phase))  # steep on one side
    strength = np.clip(0.75 + 0.28 * mid, 0.15, 1.3)
    ripple = strength * crest ** 1.4
    tone = 1.0 + 0.055 * (ripple - 0.4) + 0.020 * mid + 0.030 * small + 0.060 * grain
    colour = np.array([171.0, 156.0, 127.0], dtype=np.float32)
    image = colour * tone[..., None].astype(np.float32)
    # darker organic dust collects in the troughs
    dust = smoothstep(0.55, 0.05, ripple) * np.clip(0.55 + 0.35 * small + 0.25 * mid, 0, 1)
    image = blend(image, (118.0, 108.0, 86.0), 0.30 * dust)
    # dark and light mineral grains
    speck = noise(shape, extent, rng, (2.2 * pitch[0], 3.4), 0.0)
    image = image * (1 - 0.30 * smoothstep(2.1, 2.9, speck))[..., None]
    image = blend(image, (225.0, 225.0, 225.0), 0.40 * smoothstep(2.2, 3.0, -speck))
    shells = np.zeros(shape, dtype=np.uint8)
    for _ in range(int(90 * (tile_mm / 2400) ** 2)):
        c = (int(rng.integers(size)) * 16, int(rng.integers(size)) * 16)
        r = float(np.clip(np.exp(rng.normal(math.log(2.4), 0.45)), 1.2, 7.0)) / pitch[0]
        cv2.ellipse(shells, c, (max(8, int(16 * r)), max(6, int(16 * r * rng.uniform(0.35, 0.9)))),
                    float(rng.uniform(0, 180)), 0, float(rng.choice([180, 250, 360])),
                    int(rng.integers(110, 230)), -1, cv2.LINE_AA, 4)
    shell = shells.astype(np.float32) / 255.0
    image = blend(image, (214.0, 206.0, 190.0), 0.75 * shell)
    height = 11.0 * ripple + 1.6 * mid + 0.55 * small + 0.16 * grain + 0.9 * shell
    sx, sy = slopes(height.astype(np.float32), pitch)
    return to_uint8(image, rng), encode_normal(sx, sy)


def rock_texture(seed: int, size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Return a tileable grey-brown rock (albedo, normal); one repeat is about 0.5 m."""
    rng = np.random.default_rng(seed)
    shape, extent, pitch = (size, size), (500.0, 500.0), (500.0 / size,) * 2
    large = noise(shape, extent, rng, (90, 500), 1.4)
    mid = noise(shape, extent, rng, (14, 90), 1.2)
    grain = noise(shape, extent, rng, (2.2 * pitch[0], 9), 0.4)
    image = np.array([104.0, 98.0, 86.0], np.float32) * (1 + 0.10 * large + 0.10 * mid
                                                         + 0.07 * grain)[..., None]
    growth = smoothstep(0.4, 1.8, large + 0.5 * mid)
    image = blend(image, (88.0, 92.0, 62.0), 0.5 * growth)
    sx, sy = slopes(2.2 * large + 1.8 * mid + 0.35 * grain, pitch)
    return to_uint8(image, rng), encode_normal(sx, sy)


def plant_texture(seed: int, size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Return a seagrass blade texture: u across the blade, v from root (0) to tip (1)."""
    rng = np.random.default_rng(seed)
    shape, extent, pitch = (size, size), (300.0, 60.0), (300.0 / size, 60.0 / size)
    fibre = noise(shape, extent, rng, (2.0, 12), 0.6, stretch=(14.0, 1.0))
    blotch = noise(shape, extent, rng, (15, 120), 1.1)
    tip = np.linspace(1, 0, size, dtype=np.float32)[:, None]
    image = np.array([74.0, 92.0, 48.0], np.float32) * (1 + 0.10 * fibre + 0.10 * blotch)[..., None]
    image = blend(image, (112.0, 96.0, 60.0), np.clip(0.55 * tip ** 2 + 0.22 * blotch, 0, 0.8))
    sx, sy = slopes(0.25 * fibre, pitch)
    return to_uint8(image, rng), encode_normal(sx, sy)


# --- clutter -------------------------------------------------------------------------------------
def rock_mesh(rng: np.random.Generator, size: float) -> Mesh:
    """Return a closed, bumpy rock (320 triangles) of about ``size`` m, centred at the origin."""
    g = (1 + math.sqrt(5)) / 2
    v = np.array([(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g),
                  (0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)], float)
    f = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
                  (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
                  (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])
    for _ in range(2):
        cache: dict[tuple[int, int], int] = {}
        points, faces = v.tolist(), []

        def middle(i: int, j: int) -> int:
            key = (min(i, j), max(i, j))
            if key not in cache:
                cache[key] = len(points)
                points.append([0.5 * (a + b) for a, b in zip(points[i], points[j])])
            return cache[key]

        for a, b, c in f.tolist():
            ab, bc, ca = middle(a, b), middle(b, c), middle(c, a)
            faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        v, f = np.array(points), np.array(faces)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    lobes = rng.normal(size=(9, 3))
    lobes /= np.linalg.norm(lobes, axis=1, keepdims=True)
    r = 1 + 0.16 * np.sin(2.6 * v @ lobes[:5].T + rng.uniform(0, 6.3, 5)).sum(1) / math.sqrt(5)
    for direction in lobes[5:]:  # a few flat broken faces
        r = np.minimum(r, rng.uniform(0.74, 0.95) / np.maximum(v @ direction, 1e-3))
    v = v * r[:, None] * (1.0, rng.uniform(0.65, 0.95), rng.uniform(0.45, 0.75)) * 0.5 * size
    turn = rng.uniform(0, 2 * math.pi)
    v = v @ np.array([[math.cos(turn), math.sin(turn), 0], [-math.sin(turn), math.cos(turn), 0],
                      [0, 0, 1]])
    n = objio.smooth_normals(v, f)
    # box projection: every triangle takes the two axes it faces least, corners are not shared
    a = np.abs(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])).argmax(1)
    keep = np.array([(1, 2), (0, 2), (0, 1)])[a]
    corners = v[f]
    uv = np.take_along_axis(corners, keep[:, None, :].repeat(3, 1), 2) / 0.5
    flat = Mesh(corners.reshape(-1, 3), uv.reshape(-1, 2), n[f].reshape(-1, 3),
                np.arange(3 * len(f)).reshape(-1, 3))
    return objio.orient(flat)


def plant_mesh(rng: np.random.Generator, height: float) -> Mesh:
    """Return a small tuft of seagrass blades, rooted at the origin, growing towards -z."""
    blades = []
    for _ in range(int(rng.integers(9, 15))):
        size = height * rng.uniform(0.55, 1.0)
        lean, turn = rng.uniform(0.10, 0.55), rng.uniform(0, 2 * math.pi)
        width = rng.uniform(0.006, 0.011)
        t = np.linspace(0, 1, 5)
        out = lean * size * t ** 1.8
        up = -size * (t - 0.18 * lean * t ** 2) + 0.02
        root = rng.normal(0, 0.028, 2)
        axis = np.array([math.cos(turn), math.sin(turn)])
        side = np.array([-axis[1], axis[0]])
        half = width * np.array([0.8, 1.0, 0.95, 0.7, 0.12])
        middle = np.column_stack([root + out[:, None] * axis, up])
        v = np.concatenate([middle - np.column_stack([half[:, None] * side, np.zeros(5)]),
                            middle + np.column_stack([half[:, None] * side, np.zeros(5)])])
        along = np.gradient(middle, axis=0)
        normal = np.cross(np.append(side, 0.0), along)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        uv = np.concatenate([np.column_stack([np.zeros(5), t]), np.column_stack([np.ones(5), t])])
        f = np.array([(i, i + 5, i + 6) for i in range(4)] + [(i, i + 6, i + 1) for i in range(4)])
        front = objio.orient(Mesh(v, uv, np.vstack([normal, normal]), f))
        # back faces are culled, so every blade gets a second side
        blades += [front, Mesh(front.v, front.uv, -front.n, front.f[:, [0, 2, 1]])]
    return objio.merge(blades)
