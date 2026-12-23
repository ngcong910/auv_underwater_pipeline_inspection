"""Builds a complete pipeline scene: pipe, welds, seabed, defects, catalogue, Stonefish fragment.

Order of work: route and vertical profile -> sections and welds -> seabed mesh -> burial measured on
that mesh -> placement of defects on the exposed surface -> textures and meshes (process pool) ->
``fragment.xml`` and ``catalog.json``.

All random numbers come from the seed of the preset, so the same preset gives the same catalogue.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import xml.etree.ElementTree as ElementTree
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from . import centerline, defects, objio, paths, pipe_textures, seabed
from .centerline import Element, Joint, PipeSurface, Section
from .objio import Mesh

GENERATOR_VERSION = "2.0"
PIPELINES = "assets/pipelines"
PATCH_OFFSET = 0.0004  # m, patch above the pipe surface
LABEL_OFFSET = 0.0007  # m, label mesh above the pipe surface
STRIP_DEPTH = 0.0008  # m, hidden shadow strip below the pipe surface
STRIP_STEP = 0.45  # m, ring spacing of the shadow strip in straight sections
CAP_RINGS = 5  # rings of the closing heads
MAX_THETA_DEG = 120.0  # defects stay on this part of the circumference
CONTACT_MARGIN_DEG = 3.0  # and this far above the sand
WORKERS = 6

# independent random streams: a change in one part does not change the others
ROUTE, TERRAIN, BURIAL, MESH, LOOKS, PLACEMENT, CLUTTER, ITEMS = range(8)


class PresetError(ValueError):
    """The preset contains a missing or impossible value."""


# --- preset --------------------------------------------------------------------------------------
def preset_path(name: str) -> Path:
    """Return the file of a preset given by name or by path."""
    path = Path(name)
    if path.suffix in (".yaml", ".yml"):
        return path
    return paths.simulation_root() / PIPELINES / "presets" / f"{name}.yaml"


def load_preset(name: str) -> dict:
    """Read a preset file and check the keys the generator needs."""
    path = preset_path(name)
    if not path.is_file():
        known = sorted(p.stem for p in preset_path("x").parent.glob("*.yaml"))
        raise PresetError(f"preset {path} does not exist; known presets: {', '.join(known)}")
    preset = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("name", "seed", "water_depth_m", "pipe", "route", "seabed", "burial", "coating",
                "defects", "stains", "clutter", "textures"):
        if key not in preset:
            raise PresetError(f"{path}: '{key}' is missing")
    if preset["clutter"] not in ("none", "minimal"):
        raise PresetError(f"{path}: clutter must be none or minimal")
    known = {"crack": defects.CRACK_SUBTYPES, "corrosion": defects.CORROSION_SUBTYPES}
    for cls, subtypes in known.items():
        unknown = set(preset["defects"][cls]) - set(subtypes)
        if unknown:
            raise PresetError(f"{path}: unknown {cls} subtype {sorted(unknown)}")
    unknown = set(preset["stains"]) - set(defects.STAIN_SUBTYPES)
    if unknown:
        raise PresetError(f"{path}: unknown stain subtype {sorted(unknown)}")
    coating = preset["coating"]
    unknown = set(coating["textures"]) - set(pipe_textures.COATINGS)
    unknown |= {n for zone in coating["zones"] for n in zone["names"]} - set(coating["textures"])
    if unknown:
        raise PresetError(f"{path}: unknown coating {sorted(unknown)}")
    return preset


def preset_digest(preset: dict) -> str:
    """Return a fingerprint of the preset content and of the generator version."""
    text = json.dumps([GENERATOR_VERSION, preset], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# --- layout --------------------------------------------------------------------------------------
@dataclass
class Run:
    """One pipe joint, weld to weld.  Its meshes share one origin, so they fit bit by bit."""

    index: int
    s0: float
    s1: float
    origin: np.ndarray  # m, world; multiples of 1/64 m are exact in 32-bit floats
    coating: int  # index into the coating textures
    shift: float  # texture offset along the pipe (repeats)


@dataclass
class Item:
    """A defect or stain that is placed on the pipe."""

    name: str
    cls: str
    subtype: str
    seed: int
    asset_id: str
    patch: str = ""  # entity name of the patch, empty for stains (the stain is its own patch)
    texel: float = 0.0
    shape: defects.Shape | None = None
    bounds: tuple[float, float, float, float] = (0, 0, 0, 0)  # patch extent, mm
    section: int = -1
    s: float = 0.0
    theta: float = 0.0


@dataclass
class Layout:
    """Everything about the scene that is decided before textures are painted."""

    preset: dict
    radius: float
    surface: PipeSurface
    axis: centerline.Axis
    joints: list[Joint]
    runs: list[Run]
    ground: seabed.Seabed
    sand: seabed.SeabedMesh
    burial: seabed.BurialMeasurement
    items: list[Item] = field(default_factory=list)
    stains: list[Item] = field(default_factory=list)

    @property
    def sections(self) -> list[Section]:
        """Return the sections in order of arc length."""
        return self.surface.sections


def _rng(preset: dict, *stream: int) -> np.random.Generator:
    return np.random.default_rng([int(preset["seed"]), *stream])


def _route(preset: dict) -> list[Element]:
    route, bend = preset["route"], float(preset["pipe"]["bend_radius_m"])
    if "random" in route:
        r = route["random"]
        return centerline.random_route(
            _rng(preset, ROUTE), float(route["total_length_m"]), int(r["straights"]),
            r["elbow_deg"], r["straight_m"], bend, float(r["heading_limit_deg"]),
            float(r["clearance_m"]))
    elements = []
    for item in route["elements"]:
        (kind, value), = item.items()
        elements.append(Element("straight", float(value)) if kind == "straight_m"
                        else centerline.elbow(float(value), bend))
    return elements


def _terrain_settings(preset: dict) -> seabed.SeabedSettings:
    s = preset["seabed"]
    return seabed.SeabedSettings(
        depth=float(preset["water_depth_m"]), relief_rms=float(s["relief_rms_m"]),
        relief_wavelength=tuple(s["relief_wavelength_m"]), texture_rms=float(s["bedform_rms_m"]),
        step=float(s["grid_step_m"]), corridor=float(s["corridor_m"]),
        outer_step=float(s["outer_step_m"]), tile_length=float(s["tile_length_m"]),
        far=float(s["skirt_m"]))


def build_geometry(preset: dict) -> Layout:
    """Build route, sections, seabed mesh and the burial measured on it."""
    pipe = preset["pipe"]
    radius = 0.5 * float(pipe["diameter_m"])
    settings = _terrain_settings(preset)
    terrain = seabed.Terrain(settings, _rng(preset, TERRAIN))
    b = preset["burial"]
    drop = radius * math.cos(math.pi * float(b["nominal"]))

    def make_axis(path: centerline.PlanPath) -> centerline.Axis:
        return centerline.Axis(path, lambda x, y: terrain.base(x, y) - drop,
                               max_slope=math.radians(float(pipe["max_slope_deg"])),
                               min_radius=float(pipe["min_vertical_radius_m"]))

    try:
        axis = centerline.with_total_length(
            _route(preset), float(preset["route"]["total_length_m"]), make_axis)
    except (ValueError, RuntimeError) as error:
        raise PresetError(f"route: {error}") from error
    sections, joints = centerline.split_sections(
        axis, float(pipe["section_length_m"]), float(pipe["joint_length_m"]),
        float(pipe["max_ring_step_deg"]), float(pipe["ring_sagitta_mm"]) / 1000.0)
    surface = PipeSurface(axis, sections, radius)
    burial = seabed.Burial(_rng(preset, BURIAL), float(b["nominal"]), b["limits"],
                           b["wavelength_m"], b.get("stretches") or ())
    ground = seabed.Seabed(terrain, burial, axis, radius)
    sand = seabed.build_mesh(ground, settings, surface, _rng(preset, MESH))
    stations = np.arange(0.0, surface.length, float(preset["seabed"]["grid_step_m"])) + 0.07
    stations = stations[stations < surface.length]
    near = np.abs(sand.d[sand.f]).min(1) < 0.8
    measured = seabed.measure_burial(sand.v[sand.f[near]], surface, stations)
    return Layout(preset, radius, surface, axis, joints, _runs(preset, surface), ground, sand,
                  measured)


def _runs(preset: dict, surface: PipeSurface) -> list[Run]:
    """Choose origin, coating batch and texture shift of every pipe joint."""
    rng = _rng(preset, LOOKS)
    names = list(preset["coating"]["textures"])
    zones = preset["coating"]["zones"]
    runs: list[Run] = []
    for section in surface.sections:
        if runs and runs[-1].index == section.run:
            runs[-1].s1 = section.s1
            continue
        zone = next((z for z in zones if section.s0 < float(z["until_m"])), zones[-1])
        choice = str(zone["names"][int(rng.integers(len(zone["names"])))])
        if section.kind == "elbow" and runs:
            choice = names[runs[-1].coating]
        runs.append(Run(section.run, section.s0, section.s1, np.zeros(3), names.index(choice),
                        round(float(rng.random()), 4)))
    for run in runs:
        centre = surface.frame(np.array([0.5 * (run.s0 + run.s1)]))[0][0]
        run.origin = np.round(centre * 64.0) / 64.0
    return runs


# --- defects: shapes and placement ---------------------------------------------------------------
def _make_shape(task: tuple) -> tuple[defects.Shape, float, tuple]:
    """Create a shape that fits one texture (worker function)."""
    cls, subtype, seed, texel, max_px = task
    for attempt in range(40):
        shape = defects.make_shape(cls, subtype, np.random.default_rng([seed, 0, attempt]))
        size = defects.texel_for(shape, texel, max_px)
        try:
            layout = defects.PatchLayout(shape, size, max_px)
        except defects.LayoutError:
            continue
        return shape, size, layout.bounds()
    raise RuntimeError(f"no {subtype} fits a texture of {max_px} px")


def _list_items(preset: dict) -> tuple[list[Item], list[Item]]:
    """Return the wanted defects and stains with their own random seeds."""
    rng = _rng(preset, ITEMS)
    tag = {"crack": "CRK", "corrosion": "COR", "stain": "STN"}
    groups = {"crack": preset["defects"]["crack"], "corrosion": preset["defects"]["corrosion"],
              "stain": preset["stains"]}
    out: dict[str, list[Item]] = {}
    used: set[int] = set()
    for cls, table in groups.items():
        subtypes = [name for name, count in table.items() for _ in range(int(count))]
        subtypes = [subtypes[i] for i in rng.permutation(len(subtypes))]
        out[cls] = []
        for k, subtype in enumerate(subtypes):
            seed = int(rng.integers(1, 2 ** 31 - 1))
            while seed in used:
                seed = int(rng.integers(1, 2 ** 31 - 1))
            used.add(seed)
            out[cls].append(Item(f"{cls}_{k:04d}", cls, subtype, seed,
                                 f"{tag[cls]}-{subtype}-{seed:08x}"))
    found = out["crack"] + out["corrosion"]
    for k, item in enumerate(found):
        item.patch = f"pipe_patch_{k:04d}"
    return found, out["stain"]


def band_half_length(joint: Joint) -> float:
    """Return half the length of the coating band over a weld (m)."""
    return 0.22 if joint.kind == "field" else 0.09


def _place(layout: Layout) -> None:
    """Choose section, s and theta for all defects and stains without any overlap."""
    preset, radius = layout.preset, layout.radius
    rng = _rng(preset, PLACEMENT)
    bands = [(j.s, band_half_length(j) + 0.03) for j in layout.joints]
    straight = [sec for sec in layout.sections if sec.kind == "straight"]
    free = {}
    for sec in straight:
        lo, hi = sec.s0 + 0.03, sec.s1 - 0.03
        for s, half in bands:
            if s - half <= sec.s0 <= s + half:
                lo = max(lo, s + half)
            if s - half <= sec.s1 <= s + half:
                hi = min(hi, s - half)
        free[sec.index] = (lo, hi)
    wanted = int(round((1.0 - float(preset["defects"]["free_sections"])) * len(layout.sections)))
    chosen = [straight[i].index for i in sorted(rng.permutation(len(straight))[:max(1, wanted)])]
    taken: dict[int, list[tuple[float, float, float, float]]] = {k: [] for k in free}

    def attempt(item: Item, index: int, gap: float) -> bool:
        lo, hi = free[index]
        x0, y0, x1, y1 = (v / 1000.0 for v in item.bounds)
        if hi - lo < x1 - x0:
            return False
        s = float(rng.uniform(lo - x0, hi - x1))
        left, right = layout.burial.contact_deg(s + x0, s + x1)
        low = -math.radians(min(MAX_THETA_DEG, left - CONTACT_MARGIN_DEG)) * radius
        high = math.radians(min(MAX_THETA_DEG, right - CONTACT_MARGIN_DEG)) * radius
        if high - low < y1 - y0:
            return False
        arc = float(rng.uniform(low - y0, high - y1))
        box = (s + x0, arc + y0, s + x1, arc + y1)
        if any(box[0] < b[2] + gap and b[0] < box[2] + gap and box[1] < b[3] + gap
               and b[1] < box[3] + gap for b in taken[index]):
            return False
        taken[index].append(box)
        item.section, item.s, item.theta = index, s, arc / radius
        return True

    # largest first; every chosen section gets one defect before any gets a second one
    order = sorted(layout.items, key=lambda i: -(i.bounds[2] - i.bounds[0])
                   * (i.bounds[3] - i.bounds[1]))
    waiting = [chosen[i] for i in rng.permutation(len(chosen))]
    for item in order + layout.stains:
        pool = chosen if item.cls != "stain" else list(free)
        first = [waiting.pop()] if waiting and item.cls != "stain" else []
        tries = first * 60 + [pool[int(rng.integers(len(pool)))] for _ in range(1500)]
        if not any(attempt(item, index, 0.012) for index in tries):
            raise PresetError(f"no room for {item.name} ({item.subtype}); reduce the number of "
                              "defects or the share of free sections")


def build_layout(preset: dict, run_all: Callable | None = None) -> Layout:
    """Build the geometry and place all defects and stains."""
    layout = build_geometry(preset)
    layout.items, layout.stains = _list_items(preset)
    t = preset["textures"]
    everything = layout.items + layout.stains
    tasks = [(i.cls, i.subtype, i.seed, tuple(t["patch_texel_mm"]), int(t["patch_max_px"]))
             for i in everything]
    results = run_all(_make_shape, tasks) if run_all else list(map(_make_shape, tasks))
    for item, (shape, texel, bounds) in zip(everything, results):
        item.shape, item.texel, item.bounds = shape, texel, bounds
    _place(layout)
    return layout


# --- pipe meshes ---------------------------------------------------------------------------------
def _tube(surface: PipeSurface, s: np.ndarray, offset: np.ndarray, slope: np.ndarray,
          theta: np.ndarray, u: np.ndarray, origin: np.ndarray) -> Mesh:
    """Sweep rings at stations ``s`` with radius R + offset; ``slope`` = d(offset)/ds."""
    count = len(theta)
    ss, tt = np.repeat(s, count), np.tile(theta, len(s))
    p, n = surface.point(ss, tt, np.repeat(offset, count))
    t = surface.frame(ss)[1]
    n = n - np.repeat(slope, count)[:, None] * t
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    uv = np.column_stack([np.repeat(u, count), np.tile((theta + math.pi) / (2 * math.pi), len(s))])
    return objio.orient(Mesh(p - origin, uv, n, objio.grid_faces(len(s), count)))


def _cap(surface: PipeSurface, at_end: bool, theta: np.ndarray, u: float, per_metre: float,
         origin: np.ndarray, rings: int = CAP_RINGS) -> Mesh:
    """Return a 2:1 elliptical head that closes the pipe, textured by projection on the axis."""
    s = np.array([surface.length if at_end else 0.0])
    c, t, up, right = (a[0] for a in surface.frame(s))
    outward = t if at_end else -t
    r, depth = surface.radius, 0.5 * surface.radius
    phi = np.linspace(0.0, 0.5 * math.pi, rings + 1)[:-1]
    radial = np.cos(theta)[:, None] * up + np.sin(theta)[:, None] * right
    v = [c + r * math.cos(f) * radial + depth * math.sin(f) * outward for f in phi]
    n = [radial * math.cos(f) / r + outward * math.sin(f) / depth for f in phi]
    v, n = np.vstack(v + [(c + depth * outward)[None]]), np.vstack(n + [outward[None]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    uv = np.column_stack([u + (v - c) @ up * per_metre, 0.5 + (v - c) @ right / (2 * math.pi * r)])
    count, tip = len(theta), len(v) - 1
    last = (rings - 1) * count
    fan = np.array([(last + j, last + j + 1, tip) for j in range(count - 1)])
    return objio.orient(Mesh(v - origin, uv, n, np.vstack([objio.grid_faces(rings, count), fan])))


def strip_rings(kind: str, length: float, rings: int) -> int:
    """Return the number of rings of the shadow strip in a section with ``rings`` rings."""
    # an elbow needs all rings of the pipe: longer edges would cut the corner and leave the pipe
    return rings if kind == "elbow" else max(1, math.ceil(length / STRIP_STEP)) + 1


def hidden_vertices(kind: str, length: float, rings: int, at_start: bool, at_end: bool) -> int:
    """Return the number of vertices of the shadow strip, closing heads included."""
    return 2 * strip_rings(kind, length, rings) + 2 * CAP_RINGS * (at_start + at_end)


def _shadow_strip(layout: Layout, section: Section, origin: np.ndarray) -> Mesh:
    """Return a hidden strip inside the pipe, just above the sand level, that faces down.

    The simulator draws only back faces into the shadow map of the sun.  The back side of the pipe
    is below the sand there, so without this strip a thin line of sunlight shines through the pipe
    along the contact with the sand.
    """
    surface = layout.surface
    count = strip_rings(section.kind, section.length, len(section.stations))
    s = (section.stations if section.kind == "elbow"
         else np.linspace(section.s0, section.s1, count))
    # highest sand within one step, so the strip stays above the sand between its own rings
    contact = np.array([layout.burial.contact_deg(v - STRIP_STEP, v + STRIP_STEP) for v in s])
    left, right = np.radians(np.minimum(contact - 4.0, 172.0)).T
    ss = np.repeat(s, 2)
    p, _ = surface.point(ss, np.stack([-left, right], 1).ravel(), -STRIP_DEPTH)
    uv = np.column_stack([ss - section.s0, np.tile([0.0, 0.3], len(s))])
    parts = [Mesh(p - origin, uv, -surface.frame(ss)[2], objio.grid_faces(len(s), 2))]
    for end, k in ((0.0, 0), (surface.length, -1)):  # the same level inside the closing heads
        if s[k] != end:
            continue
        c, t, up, across = (v[0] for v in surface.frame(s[k:][:1]))
        r = surface.radius - STRIP_DEPTH
        level = r * min(max(math.cos(left[k]), math.cos(right[k])), -0.05)
        reach = 0.5 * r * math.sqrt(1.0 - (level / r) ** 2)
        x = reach * np.sin(np.linspace(0.0, 0.5 * math.pi, CAP_RINGS))
        half = np.sqrt(np.maximum(r ** 2 * (1.0 - (2.0 * x / r) ** 2) - level ** 2, 1e-8))
        x, half = np.repeat(x, 2), np.stack([-half, half], 1).ravel()
        p = (c + (t if k else -t) * x[:, None] + up * level + across * half[:, None])
        parts.append(Mesh(p - origin, np.column_stack([x, half]), np.tile(-up, (len(p), 1)),
                          objio.grid_faces(CAP_RINGS, 2)))
    return objio.orient(objio.merge(parts))


def section_mesh(layout: Layout, section: Section) -> Mesh:
    """Return the visual mesh of a section in the frame of its run (m).

    Vertex order: the rings (``segments`` + 1 vertices each), the hidden shadow strip, then the
    closing head of the first and last section.
    """
    preset = layout.preset
    run = layout.runs[section.run]
    theta = np.linspace(-math.pi, math.pi, int(preset["pipe"]["segments"]) + 1)
    per_metre = 1.0 / float(preset["textures"]["section_length_m"])
    u = (section.stations - run.s0) * per_metre + run.shift
    zero = np.zeros(len(section.stations))
    parts = [_tube(layout.surface, section.stations, zero, zero, theta, u, run.origin)]
    parts.append(_shadow_strip(layout, section, run.origin))
    if section.s0 == 0.0:
        parts.append(_cap(layout.surface, False, theta, float(u[0]), per_metre, run.origin))
    if section.s1 == layout.surface.length:
        parts.append(_cap(layout.surface, True, theta, float(u[-1]), per_metre, run.origin))
    return objio.merge(parts)


def section_collision(layout: Layout, section: Section, sides: int = 18) -> Mesh:
    """Return a closed low-polygon tube for the physics engine."""
    run, surface = layout.runs[section.run], layout.surface
    stations = section.stations
    if section.kind == "straight":  # used as a convex hull: the ends and the middle are enough
        stations = stations[[0, len(stations) // 2, -1]] if len(stations) > 2 else stations
    else:
        stations = np.linspace(section.s0, section.s1, int(abs(section.angle_deg) / 7.5) + 2)
    theta = np.linspace(-math.pi, math.pi, sides + 1)[:-1]
    r = 0.5 * (1.0 + 1.0 / math.cos(math.pi / sides)) - 1.0  # mean radius equals the pipe radius
    ss, tt = np.repeat(stations, sides), np.tile(theta, len(stations))
    p, n = surface.point(ss, tt, r * layout.radius)
    c = surface.frame(stations[[0, -1]])
    p = np.vstack([p, c[0]]) - run.origin
    n = np.vstack([n, -c[1][:1], c[1][1:]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    faces, count = [], len(stations)
    for i in range(count - 1):
        for j in range(sides):
            a, b = i * sides + j, i * sides + (j + 1) % sides
            faces += [(a, b, b + sides), (a, b + sides, a + sides)]
    last, tip = (count - 1) * sides, count * sides
    faces += [(tip, (j + 1) % sides, j) for j in range(sides)]
    faces += [(tip + 1, last + j, last + (j + 1) % sides) for j in range(sides)]
    faces = np.array(faces)
    mesh = Mesh(p, np.column_stack([ss.tolist() + [0, 1], tt.tolist() + [0, 0]]), n, faces)
    # one consistent winding, outward
    volume = np.einsum("ij,ij->i", p[faces[:, 0]] - p.mean(0), mesh.face_vectors()).sum()
    return mesh if volume > 0 else Mesh(mesh.v, mesh.uv, mesh.n, faces[:, [0, 2, 1]])


def joint_meshes(layout: Layout, joint: Joint) -> tuple[Mesh, Mesh]:
    """Return the coating band and the weld bead over a girth weld."""
    origin = layout.runs[joint.run_before].origin
    half, field_joint = band_half_length(joint), joint.kind == "field"
    # steep ends: the band has fewer facets than the pipe and a flat end would look jagged
    thick, taper = (0.0030, 0.007) if field_joint else (0.0016, 0.004)
    theta = np.radians(np.linspace(-168.0, 168.0, 46))  # the rest is always in the sand
    at = np.array([-half, taper - half, 0.0, half - taper, half])
    lift = np.array([-0.0004, thick, thick, thick, -0.0004])
    k = thick / taper
    band = _tube(layout.surface, joint.s + at, lift, np.array([k, 0.35 * k, 0, -0.35 * k, -k]),
                 theta, (at + half) / (2 * half), origin)
    width, crown = (0.034, 0.0032) if field_joint else (0.017, 0.0026)
    x = np.array([-0.5, -0.22, 0.22, 0.5]) * width
    lift = thick + np.array([-0.0004, 0.86, 0.86, -0.0004]) * np.array([1, crown, crown, 1])
    side = crown / (0.28 * width)
    bead = _tube(layout.surface, joint.s + x, lift, side * np.array([1.0, 0.3, -0.3, -1.0]),
                 theta, x / width + 0.5, origin)
    if _rng(layout.preset, LOOKS, 2, joint.index).random() < 0.5:
        # half of the joints show the texture turned by 180 deg (a mirror image would invert the
        # relief of the normal map)
        band, bead = (Mesh(m.v, 1.0 - m.uv, m.n, m.f) for m in (band, bead))
    return band, bead


def patch_meshes(layout: Layout, item: Item, patch: defects.PatchLayout
                 ) -> tuple[Mesh, Mesh | None]:
    """Return the patch mesh and, for defects, the label mesh, both in the frame of the run."""
    surface, run = layout.surface, layout.runs[layout.sections[item.section].run]
    arc = 1000.0 * layout.radius

    def lift(xy: np.ndarray, uv: np.ndarray, faces: np.ndarray, offset: float) -> Mesh:
        p, n = surface.point(item.s + xy[:, 0] / 1000.0, item.theta + xy[:, 1] / arc, offset)
        return objio.orient(Mesh(p - run.origin, uv, n, faces))

    breaks = (surface.s - item.s) * 1000.0
    mesh = lift(*patch.patch(breaks.tolist()), PATCH_OFFSET)
    if item.cls == "stain":
        return mesh, None
    return mesh, lift(*patch.label(), LABEL_OFFSET)


# --- worker functions ----------------------------------------------------------------------------
_BASE: dict[str, pipe_textures.SectionTexture] = {}


def _paint_item(task: dict) -> dict:
    """Paint one patch and write its two textures (worker function)."""
    key = task["base"]
    if key not in _BASE:
        _BASE[key] = pipe_textures.SectionTexture(
            pipe_textures.load_png(Path(key + "_albedo.png")),
            pipe_textures.load_png(Path(key + "_normal.png")), task["length_mm"],
            task["circumference_mm"])
    shape: defects.Shape = task["shape"]
    layout = defects.PatchLayout(shape, task["texel"], task["max_px"])
    canvas = layout.canvas
    rng = np.random.default_rng([task["seed"], 1])
    base = defects.Painted(*_BASE[key].sample(canvas.x + task["along_mm"],
                                              canvas.y + task["arc_mm"]))
    painted = defects.PAINTERS[shape.cls](canvas, base, shape, rng, task["down"])
    albedo = pipe_textures.to_uint8(painted.rgb, rng)
    normal = pipe_textures.encode_normal(painted.sx, painted.sy)
    mean = albedo.reshape(-1, 3).mean(0).round().astype(int).tolist()
    pipe_textures.save_png(Path(task["out"] + "_albedo.png"), layout.texture(albedo, mean))
    pipe_textures.save_png(Path(task["out"] + "_normal.png"),
                           layout.texture(normal, (128, 128, 255)))
    lit = pipe_textures.shade(albedo, normal)
    scale = min(1.0, 300 / lit.shape[1], 220 / lit.shape[0])
    if scale < 1.0:
        lit = cv2.resize(lit, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return {"size": [int(n) for n in layout.size], "cells": len(layout.cells), "thumb": lit}


def _paint_shared(task: tuple) -> None:
    """Create one shared texture pair (worker function)."""
    kind, out, args = task
    albedo, normal = {"coating": lambda name, *a: pipe_textures.coating_texture(
                          pipe_textures.COATINGS[name], *a),
                      "sleeve": pipe_textures.sleeve_texture, "weld": pipe_textures.weld_texture,
                      "sand": seabed.sand_texture, "rock": seabed.rock_texture,
                      "plant": seabed.plant_texture}[kind](*args)
    pipe_textures.save_png(Path(out + "_albedo.png"), albedo)
    pipe_textures.save_png(Path(out + "_normal.png"), normal)


def _start_worker() -> None:
    cv2.setNumThreads(1)


class _Workers:
    """Process pool that falls back to this process when no worker can be started."""

    def __init__(self, count: int, log: Callable[[str], None]) -> None:
        self.count, self.log, self.pool = count, log, None

    def __enter__(self) -> "_Workers":
        return self

    def __exit__(self, *error: Any) -> None:
        self._close()

    def _close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None

    def map(self, function: Callable, tasks: Sequence) -> list:
        """Return the results of ``function`` for all tasks, in order."""
        while self.count > 1:
            try:
                if self.pool is None:
                    self.pool = ProcessPoolExecutor(self.count, initializer=_start_worker)
                return list(self.pool.map(function, tasks))
            except (PermissionError, BlockingIOError, BrokenExecutor) as error:
                # the system refused to start a process: try again with fewer, tasks are repeatable
                self._close()
                self.count //= 2
                self.log(f"worker processes failed ({error}); continuing with {self.count}")
        return [function(t) for t in tasks]


# --- output --------------------------------------------------------------------------------------
class Writer:
    """Collects looks, bodies and statistics while files are written."""

    def __init__(self, out: Path, data_root: Path, preset: dict, textures: bool) -> None:
        self.out, self.preset, self.textures = out, preset, textures
        try:
            self.prefix = Path(os.path.relpath(out, data_root)).as_posix()
        except ValueError as error:
            raise PresetError(f"{out} must be on the same drive as {data_root}: file names in a "
                              "scenario are relative to the data directory") from error
        self.root = ElementTree.Element("fragment")
        self.looks = ElementTree.SubElement(self.root, "looks")
        self.triangles: dict[str, int] = {}
        self.bodies = 0
        self.stub = ""  # collision mesh of thin decals, see _cube

    def path(self, name: str) -> str:
        """Return a file name relative to the data directory of the simulator."""
        return f"{self.prefix}/{name}"

    def look(self, name: str, texture: str, roughness: float) -> None:
        """Add a look with an albedo and a normal map."""
        ElementTree.SubElement(self.looks, "look", {
            "name": name, "gray": "1.0", "roughness": f"{roughness:.2f}", "metalness": "0.0",
            "reflectivity": "0.0", "texture": self.path(f"textures/{texture}_albedo.png"),
            "normal_map": self.path(f"textures/{texture}_normal.png")})

    def mesh(self, name: str, mesh: Mesh) -> str:
        """Write a mesh file and return its name for the scenario."""
        objio.write_obj(self.out / "meshes" / f"{name}.obj", mesh)
        return self.path(f"meshes/{name}.obj")

    def body(self, name: str, group: str, mesh: Mesh, material: str, look: str,
             origin: Sequence[float], collision: str | None, convex: bool = True) -> int:
        """Add a static body.

        ``collision`` is the name of a written collision mesh; None = the visual mesh is used.
        """
        self.triangles[group] = self.triangles.get(group, 0) + mesh.triangles
        self.bodies += 1
        visual = self.mesh(name, mesh)
        body = ElementTree.SubElement(self.root, "static", {"name": name, "type": "model"})
        parts = [("physical", collision or visual)] + ([("visual", visual)] if collision else [])
        for tag, file in parts:
            part = ElementTree.SubElement(body, tag)
            attributes = {"filename": file, "scale": "1.0"}
            if tag == "physical":
                attributes["convex"] = "true" if convex and collision else "false"
            ElementTree.SubElement(part, "mesh", attributes)
            ElementTree.SubElement(part, "origin", {"xyz": "0.0 0.0 0.0", "rpy": "0.0 0.0 0.0"})
        ElementTree.SubElement(body, "material", {"name": material})
        ElementTree.SubElement(body, "look", {"name": look})
        ElementTree.SubElement(body, "world_transform", {
            "xyz": " ".join(f"{v + 0.0:.6f}" for v in origin), "rpy": "0.0 0.0 0.0"})
        return mesh.triangles

    def finish(self) -> None:
        """Write fragment.xml."""
        ElementTree.indent(self.root, space=" ")
        text = ElementTree.tostring(self.root, encoding="unicode")
        paths.write_text(self.out / "fragment.xml", '<?xml version="1.0"?>\n' + text + "\n")


def _write_pipe(layout: Layout, writer: Writer) -> tuple[list[dict], list[dict]]:
    """Write sections, elbows, bands and beads; returns catalogue entries (sections, joints)."""
    preset = layout.preset
    sections, joints = [], []
    for section in layout.sections:
        run = layout.runs[section.run]
        collision = writer.mesh(f"{section.name}_collision", section_collision(layout, section))
        group = "pipe_elbow" if section.kind == "elbow" else "pipe_section"
        count = writer.body(section.name, group, section_mesh(layout, section), "Steel",
                            f"pl_coating_{run.coating}", run.origin, collision,
                            convex=section.kind == "straight")
        pick = (layout.burial.s >= section.s0) & (layout.burial.s < section.s1)
        f = layout.burial.fraction[pick]
        sections.append({
            "id": section.index, "name": section.name, "kind": section.kind,
            "s0_m": round(section.s0, 5), "s1_m": round(section.s1, 5),
            "length_m": round(section.length, 5), "angle_deg": round(section.angle_deg, 3),
            "pipe_piece": section.run,
            "coating": list(preset["coating"]["textures"])[run.coating],
            "rings": len(section.stations),
            "buried_fraction": {"mean": round(float(f.mean()), 4), "min": round(float(f.min()), 4),
                                "max": round(float(f.max()), 4)},
            "defects": sorted(i.name for i in layout.items if i.section == section.index),
            "triangles": count})
    writer.stub = writer.mesh("collision_stub", _cube(0.02))
    for joint in layout.joints:
        band, bead = joint_meshes(layout, joint)
        origin = layout.runs[joint.run_before].origin
        field_joint = joint.kind == "field"
        names = [f"pipe_joint_{joint.index:04d}", f"pipe_weld_{joint.index:04d}"]
        looks = ("pl_sleeve", "pl_sleeve") if field_joint else ("pl_band", "pl_weld")
        writer.body(names[0], "pipe_joint", band, "Steel", looks[0], origin, writer.stub)
        writer.body(names[1], "pipe_weld", bead, "Steel", looks[1], origin, writer.stub)
        section = layout.surface.section_at(joint.s)
        half = band_half_length(joint)
        for name, kind, length in ((names[0], "joint", 2 * half),
                                   (names[1], "weld", 0.034 if field_joint else 0.017)):
            joints.append({"id": name, "kind": kind, "subtype": f"{joint.kind}_{kind}",
                           "section_id": section.index, "s_m": round(joint.s, 5), "theta_deg": 0.0,
                           "length_mm": round(1000 * length, 1)})
    return sections, joints


def _cube(size: float) -> Mesh:
    """Return a small closed cube.

    Every static body needs a collision mesh.  Patches, labels, bands and welds are thinner than
    4 mm, so they get this cube hidden inside the pipe, and the pipe itself does the contact.
    """
    v, uv, n, f = [], [], [], []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            a, b, c = np.zeros(3), np.zeros(3), np.zeros(3)
            a[axis], b[(axis + 1) % 3], c[(axis + 2) % 3] = sign, 1.0, sign
            k = len(v)
            for p, q in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                v.append((a + p * b + q * c) * 0.5 * size)
                uv.append((0.5 + 0.5 * p, 0.5 + 0.5 * q))
                n.append(a)
            f += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    return objio.orient(Mesh(np.array(v), np.array(uv, dtype=float), np.array(n), np.array(f)))


def _write_seabed(layout: Layout, writer: Writer) -> list[dict]:
    preset = layout.preset
    settings = _terrain_settings(preset)
    tiles = []
    for name, mesh in seabed.cut_tiles(layout.sand, settings, layout.surface.length,
                                       float(preset["textures"]["sand_tile_m"])):
        # the collision mesh is the visual mesh, so the altimeter measures what the camera sees
        count = writer.body(name, "seabed", mesh, "Sand", "pl_sand", (0.0, 0.0, 0.0), None)
        low, high = mesh.v.min(0), mesh.v.max(0)
        tiles.append({"id": name, "triangles": count,
                      "bounds_m": [[round(float(v), 3) for v in low],
                                   [round(float(v), 3) for v in high]]})
    return tiles


def _write_clutter(layout: Layout, writer: Writer) -> list[dict]:
    """Scatter a few rocks and seagrass tufts beside the pipe."""
    if layout.preset["clutter"] == "none":
        return []
    rng = _rng(layout.preset, CLUTTER)
    length, out = layout.surface.length, []
    counts = (("rock", max(6, round(length / 24))), ("plant", max(5, round(length / 30))))
    axis = layout.axis
    dense = np.linspace(-6.0, length + 6.0, int(length / 0.25) + 49)
    index = centerline.PathIndex(axis.frame(dense)[0][:, :2], dense)
    for kind, count in counts:
        for k in range(count):
            size = float(np.clip(np.exp(rng.normal(math.log(0.16), 0.5)), 0.06, 0.5)) \
                if kind == "rock" else float(rng.uniform(0.12, 0.30))
            for _ in range(200):
                s = float(rng.uniform(0.0, length))
                d = float(rng.choice([-1, 1]) * min(1.0 + rng.exponential(2.6), 11.0))
                c, _, _, right = (a[0] for a in axis.frame(np.array([s])))
                x, y = c[0] + d * right[0], c[1] + d * right[1]
                if abs(index.project(np.array([[x, y]]))[1][0]) > 0.9 + 0.5 * size:
                    break
            foot = index.project(np.array([[x, y]]))
            z = float(layout.ground.depth(np.array([x]), np.array([y]), *foot)[0])
            name = f"{kind}_{k:04d}"
            if kind == "rock":
                mesh = seabed.rock_mesh(rng, size)
                sink = -0.35 * float(mesh.v[:, 2].max())
                writer.body(name, "clutter", mesh, "Rock", "pl_rock", (x, y, z + sink),
                            writer.mesh(f"{name}_collision", mesh))
            else:
                writer.body(name, "clutter", seabed.plant_mesh(rng, size), "Plant", "pl_plant",
                            (x, y, z), writer.stub)
            out.append({"id": name, "kind": kind, "size_m": round(size, 3),
                        "position_m": [round(v, 3) for v in (x, y, z)]})
    return out


def _entry(layout: Layout, item: Item, painted: dict | None) -> dict:
    """Return the catalogue entry of a defect or stain."""
    shape, arc = item.shape, 1000.0 * layout.radius
    x0, y0, x1, y1 = item.bounds
    entry: dict[str, Any] = {"id": item.name}
    entry["class" if item.cls != "stain" else "kind"] = item.cls
    entry.update({
        "subtype": item.subtype, "asset_id": item.asset_id, "seed": item.seed,
        "section_id": item.section, "s_m": round(item.s, 5),
        "theta_deg": round(math.degrees(item.theta), 4),
        "orientation_deg": round(shape.orientation_deg, 2), "length_mm": round(shape.length_mm, 2),
        "width_max_mm": round(shape.width_max_mm, 3)})
    area = shape.area_mm2()
    if shape.lines:
        total = sum(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for p, _ in shape.lines)
        entry["path_length_mm"] = round(total, 2)
        entry["width_mean_mm"] = round(area / total, 3)
        entry["narrowest_line_mm"] = round(shape.narrowest_mm, 3)
    else:
        entry["width_mean_mm"] = round(area / max(shape.length_mm, 1e-9), 3)
        entry["islands"] = len(shape.islands)
    entry["area_mm2"] = round(area, 2)
    entry["patch"] = {
        "entity": item.patch or item.name,
        "s0_m": round(item.s + x0 / 1000, 5), "s1_m": round(item.s + x1 / 1000, 5),
        "theta0_deg": round(math.degrees(item.theta + y0 / arc), 4),
        "theta1_deg": round(math.degrees(item.theta + y1 / arc), 4)}
    if painted:
        entry["patch"].update(size_px=painted["size"], cells=painted["cells"])
    entry["texture"] = f"textures/{item.name}_albedo.png"
    entry["normal_map"] = f"textures/{item.name}_normal.png"
    entry["texel_mm"] = round(item.texel, 4)
    entry["visual_only"] = True

    def on_pipe(points: np.ndarray) -> list[list[float]]:
        return [[round(item.s + x / 1000, 6), round(math.degrees(item.theta + y / arc), 5)]
                for x, y in points.tolist()]

    if item.cls == "stain":
        return entry
    if shape.lines:
        entry["shape"] = {"polylines": [{"points": on_pipe(p),
                                         "widths_mm": np.round(w, 3).tolist()}
                                        for p, w in shape.lines]}
    else:
        entry["shape"] = {"outlines": [{"points": on_pipe(ring), "island": k, "hole": j > 0}
                                       for k, island in enumerate(shape.islands)
                                       for j, ring in enumerate(island)]}
    return entry


def texture_statistics(data_root: Path, root: ElementTree.Element) -> dict:
    """Return number, pixels and memory of all textures that the looks use."""
    files = {v for look in root.iter("look") for k, v in look.attrib.items()
             if k in ("texture", "normal_map")}
    pixels, colour, size = 0, 0, 0
    for name in sorted(files):
        path = Path(os.path.normpath(data_root / name))
        header = path.read_bytes()[:33]
        w, h = int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big")
        pixels += w * h
        colour += w * h if name.endswith("_albedo.png") else 0
        size += path.stat().st_size
    mib = 4.0 / 3.0 / 2 ** 20  # with mipmaps
    return {"files": len(files), "megapixels": round(pixels / 1e6, 2),
            "disk_mib": round(size / 2 ** 20, 1),
            "vram_uncompressed_mib": round(4 * pixels * mib, 1),
            "vram_tex_compress_1_mib": round((0.5 * colour + 4 * (pixels - colour)) * mib, 1),
            "vram_tex_compress_2_mib": round(0.5 * pixels * mib, 1)}


def route_map(catalog: dict, line: dict[str, np.ndarray], width: int = 1400) -> np.ndarray:
    """Return a plan view of the route with the defect positions (8-bit RGB, equal scales)."""
    ink, soft, grid = (25, 25, 25), (102, 102, 102), (231, 231, 231)
    colour = {"crack": (37, 125, 224), "corrosion": (244, 114, 48)}  # validated for colour vision
    k = 2  # drawn twice as large and averaged down, that is smoother than any line filter
    xy, s = line["c"][:, :2], line["s"]
    step = 100.0 if catalog["length_m"] > 200 else 5.0
    # x (north) points to the right and y (east) down: the lines run mainly north, and a map with
    # north at the top would be very tall
    low = np.floor(xy.min(0) / step - 0.35) * step
    high = np.ceil(xy.max(0) / step + 0.35) * step
    left, top, right, bottom = 64, 74, 24, 52
    scale = (width - left - right) / (high[0] - low[0])
    height = int(top + bottom + scale * (high[1] - low[1]))
    image = Image.new("RGB", (width * k, height * k), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    font = lambda size: ImageFont.load_default(size * k)  # noqa: E731

    def at(p: np.ndarray) -> tuple[float, float]:
        return (k * (left + scale * (p[0] - low[0])), k * (top + scale * (p[1] - low[1])))

    for value in np.arange(low[0], high[0] + 0.5 * step, step):
        x, _ = at((value, low[1]))
        draw.line([(x, k * top), (x, k * (height - bottom))], fill=grid, width=k)
        draw.text((x, k * (height - bottom + 8)), f"{value:.0f}", fill=soft, font=font(12),
                  anchor="ma")
    for value in np.arange(low[1], high[1] + 0.5 * step, step):
        _, y = at((low[0], value))
        draw.line([(k * left, y), (k * (width - right), y)], fill=grid, width=k)
        draw.text((k * (left - 8), y), f"{value:.0f}", fill=soft, font=font(12), anchor="rm")
    draw.text((k * (0.5 * (left + width - right)), k * (height - 22)), "north, m", fill=soft,
              font=font(12), anchor="ma")
    draw.text((k * 8, k * (top - 20)), "east, m", fill=soft, font=font(12), anchor="la")
    draw.line([at(p) for p in xy], fill=(120, 120, 120), width=3 * k, joint="curve")
    counts = {}
    for kind in ("corrosion", "crack"):
        items = [d for d in catalog["defects"] if d["class"] == kind]
        counts[kind] = len(items)
        for d in items:
            p = [np.interp(d["s_m"], s, xy[:, 0]), np.interp(d["s_m"], s, xy[:, 1])]
            _mark(draw, at(p), kind, colour[kind], k)
    stops = np.linspace(0.0, catalog["length_m"], 5)
    for value in stops:
        x, y = at((np.interp(value, s, xy[:, 0]), np.interp(value, s, xy[:, 1])))
        draw.line([(x, y - 9 * k), (x, y - 34 * k)], fill=ink, width=k)
        draw.text((x, y - 36 * k), f"s = {value:.0f} m", fill=ink, font=font(12), anchor="mb",
                  stroke_width=3 * k, stroke_fill=(255, 255, 255))
    route = catalog["route"]
    title = (f"{catalog['name']}: {catalog['length_m']:.0f} m, {route['straights']} straights, "
             f"{len(route['elbows_deg'])} elbows")
    draw.text((k * 8, k * 8), title, fill=ink, font=font(17))
    x = k * (width - right - 250)
    for kind in ("crack", "corrosion"):
        _mark(draw, (x, k * 19), kind, colour[kind], k)
        text = f"{kind} ({counts[kind]})"
        draw.text((x + 10 * k, k * 19), text, fill=soft, font=font(13), anchor="lm")
        x += 10 * k + draw.textlength(text, font=font(13)) + 22 * k
    return np.asarray(image.resize((width, height), Image.Resampling.BOX))


def _mark(draw: ImageDraw.ImageDraw, at: tuple[float, float], kind: str, colour: tuple, k: int
          ) -> None:
    """Draw a marker with a white ring; the shape repeats what the colour says."""
    x, y = at
    for r, fill in ((6 * k, (255, 255, 255)), (4.2 * k, colour)):
        if kind == "crack":
            draw.ellipse([x - r, y - r, x + r, y + r], fill=fill)
        else:
            draw.rectangle([x - 0.9 * r, y - 0.9 * r, x + 0.9 * r, y + 0.9 * r], fill=fill)


def _contact_sheet(entries: list[tuple[str, str, np.ndarray]], columns: int) -> np.ndarray:
    """Return a labelled sheet of lit patch thumbnails."""
    cw, ch = 312, 250
    rows = max(1, math.ceil(len(entries) / columns))
    sheet = np.full((rows * ch, columns * cw, 3), 34, dtype=np.uint8)
    for k, (name, text, image) in enumerate(entries):
        r, c = divmod(k, columns)
        y, x = r * ch + 4, c * cw + (cw - image.shape[1]) // 2
        sheet[y:y + image.shape[0], x:x + image.shape[1]] = image
        cv2.putText(sheet, f"{name}  {text}", (c * cw + 6, (r + 1) * ch - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (225, 225, 225), 1, cv2.LINE_AA)
    return sheet


def _prepare_folder(out: Path, names: Sequence[str], marker: str) -> None:
    """Empty a folder of an earlier run; refuse to touch a folder that somebody else filled.

    ``marker`` is a JSON file of this generator.  It is written first and completed last, so a
    folder of an interrupted run is recognised too.
    """
    if out.is_dir() and any(out.iterdir()):
        try:
            known = "generator_version" in json.loads((out / marker).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            known = False
        if not known:
            raise PresetError(f"{out} is not empty and was not written by this generator; choose "
                              "another folder or empty it yourself")
        for name in names:
            path = out / name
            if path.is_dir():
                shutil.rmtree(path)
            elif path.is_file():
                path.unlink()
    paths.write_text(out / marker, to_json({"generator_version": GENERATOR_VERSION,
                                            "complete": False}))


def to_json(data: Any) -> str:
    """Return indented JSON with every list of plain numbers on one line."""
    text = json.dumps(data, ensure_ascii=False, indent=1)
    number = r"-?[0-9][0-9.eE+-]*"
    return re.sub(rf"\[\s*({number}(?:,\s*{number})*)\s*\]",
                  lambda m: "[" + re.sub(r"\s+", " ", m.group(1)) + "]", text) + "\n"


def is_current(out: Path, preset: dict) -> bool:
    """Return True when ``out`` already holds a complete result of exactly this preset."""
    try:
        catalog = json.loads((out / "catalog.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return catalog.get("preset_digest") == preset_digest(preset)


def generate(preset: dict, out: Path | str | None = None, data_root: Path | str | None = None,
             workers: int = WORKERS, textures: bool = True,
             log: Callable[[str], None] = lambda text: None) -> dict:
    """Generate all files of a preset and return the catalogue.

    :param out: target folder, default ``simulation/assets/pipelines/<name>``.
    :param data_root: data directory of the simulator (file names in fragment.xml are relative to
        it), default ``simulation/``.
    :param workers: number of processes, 1 = everything in this process.
    :param textures: False writes only meshes and data (used by tests; the looks then point to
        missing files).
    """
    data_root = Path(data_root) if data_root else paths.simulation_root()
    out = Path(out) if out else data_root / PIPELINES / preset["name"]
    out, data_root = Path(os.path.abspath(out)), Path(os.path.abspath(data_root))
    writer = Writer(out, data_root, preset, textures)
    _prepare_folder(out, ("meshes", "textures", "centerline.csv", "fragment.xml",
                          "preview_textures.png", "preview_map.png"), "catalog.json")
    for name in ("meshes", "textures"):
        (out / name).mkdir()
    with _Workers(max(1, min(int(workers), WORKERS)), log) as pool:
        layout = build_layout(preset, pool.map)
        log(f"geometry: {layout.surface.length:.2f} m, {len(layout.sections)} sections, "
            f"{len(layout.joints)} welds, {len(layout.items)} defects, {len(layout.stains)} stains")
        catalog = _write_all(layout, writer, data_root, pool.map, log)
    paths.write_text(out / "catalog.json", to_json(catalog))
    return catalog


def _write_all(layout: Layout, writer: Writer, data_root: Path, run_all: Callable,
               log: Callable[[str], None]) -> dict:
    preset, out = layout.preset, writer.out
    t = preset["textures"]
    folder = (out / "textures").as_posix()
    circumference = 2000.0 * math.pi * layout.radius
    length_mm = 1000.0 * float(t["section_length_m"])
    rng = _rng(preset, LOOKS, 1)
    seeds = [int(s) for s in rng.integers(1, 2 ** 31 - 1, 16)]
    coatings = list(preset["coating"]["textures"])
    used = sorted({run.coating for run in layout.runs})
    shared = [("coating", f"{folder}/coating_{k}", (coatings[k], seeds[k], tuple(t["section_px"]),
                                                    length_mm, circumference)) for k in used]
    for k in used:
        writer.look(f"pl_coating_{k}", f"coating_{k}",
                    pipe_textures.COATINGS[coatings[k]].roughness)
    kinds = {joint.kind for joint in layout.joints}
    if "field" in kinds:
        shared.append(("sleeve", f"{folder}/sleeve", (seeds[8], "sleeve", 440.0, circumference)))
        writer.look("pl_sleeve", "sleeve", 0.60)
    if "elbow" in kinds:
        shared += [("sleeve", f"{folder}/band", (seeds[9], "band", 180.0, circumference)),
                   ("weld", f"{folder}/weld", (seeds[10], 17.0, circumference))]
        writer.look("pl_band", "band", 0.55)
        writer.look("pl_weld", "weld", 0.55)
    shared.append(("sand", f"{folder}/sand", (seeds[11], int(t["sand_px"]),
                                              1000.0 * float(t["sand_tile_m"]))))
    writer.look("pl_sand", "sand", 0.92)
    if preset["clutter"] != "none":
        shared += [("rock", f"{folder}/rock", (seeds[12],)),
                   ("plant", f"{folder}/plant", (seeds[13],))]
        writer.look("pl_rock", "rock", 0.90)
        writer.look("pl_plant", "plant", 0.70)
    if writer.textures:
        run_all(_paint_shared, shared)
        log(f"textures: {len(shared)} shared pairs")
    centerline.write_centerline(out / "centerline.csv", layout.surface)
    sections, joints = _write_pipe(layout, writer)

    everything = layout.items + layout.stains
    tasks = []
    for item in everything:
        run = layout.runs[layout.sections[item.section].run]
        tasks.append({
            "shape": item.shape, "texel": item.texel, "max_px": int(t["patch_max_px"]),
            "seed": item.seed, "base": f"{folder}/coating_{run.coating}", "length_mm": length_mm,
            "circumference_mm": circumference, "out": f"{folder}/{item.name}",
            "along_mm": 1000.0 * (item.s - run.s0) + run.shift * length_mm,
            "arc_mm": 1000.0 * layout.radius * item.theta,
            "down": 1.0 if item.theta >= 0 else -1.0})
    painted = run_all(_paint_item, tasks) if writer.textures else [None] * len(tasks)
    log(f"textures: {len(tasks)} patches")
    for item in everything:
        run = layout.runs[layout.sections[item.section].run]
        patch = defects.PatchLayout(item.shape, item.texel, int(t["patch_max_px"]))
        mesh, label = patch_meshes(layout, item, patch)
        look = f"pl_{item.name}"
        writer.look(look, item.name, pipe_textures.COATINGS[coatings[run.coating]].roughness)
        if item.cls == "stain":
            writer.body(item.name, "stain", mesh, "Steel", look, run.origin, writer.stub)
        else:
            writer.body(item.patch, "pipe_patch", mesh, "Steel", look, run.origin,
                        writer.stub)
            writer.body(item.name, "label", label, "Steel", look, run.origin, writer.stub)
    tiles = _write_seabed(layout, writer)
    clutter = _write_clutter(layout, writer)
    writer.finish()
    log(f"meshes: {writer.bodies} bodies, {sum(writer.triangles.values())} triangles")

    entries = {i.name: _entry(layout, i, p) for i, p in zip(everything, painted)}
    if writer.textures:
        thumbs = [(i.name, f"{i.subtype} {i.shape.length_mm:.0f} mm", p["thumb"])
                  for i, p in zip(everything, painted)]
        pipe_textures.save_png(out / "preview_textures.png",
                               _contact_sheet(thumbs, 5 if len(thumbs) < 40 else 10), 9)
    catalog = _catalog(layout, writer, data_root, sections, joints, entries, tiles, clutter)
    if writer.textures:
        line = centerline.read_centerline(out / "centerline.csv")
        pipe_textures.save_png(out / "preview_map.png", route_map(catalog, line), 9)
    return catalog


LIBRARIES = {"cracks": "crack", "corrosion": "corrosion", "seabed": "seabed"}


def _library_asset(task: tuple) -> tuple[str, str, np.ndarray]:
    """Create a stand-alone asset: albedo, normal map, mask, vector shape (worker function)."""
    cls, subtype, seed, folder, coating, texel, max_px = task
    shape, size, _ = _make_shape((cls, subtype, seed, texel, max_px))
    x0, y0, x1, y1 = shape.bounds()
    margin = defects.MARGIN_MM[cls]
    half = [2 * math.ceil((b - a + 2 * margin) / size / 4) * size for a, b in ((x0, x1), (y0, y1))]
    canvas = defects.Canvas((-half[0], -half[1], *half), size, 0)
    rng = np.random.default_rng([seed, 1])
    circumference = 500.0 * math.pi
    surface = pipe_textures.SectionTexture(
        *pipe_textures.coating_texture(pipe_textures.COATINGS[coating], 1, (1024, 512), 5000.0,
                                       circumference), 5000.0, circumference)
    base = defects.Painted(*surface.sample(canvas.x + rng.uniform(0, 5000), canvas.y + 80.0))
    painted = defects.PAINTERS[cls](canvas, base, shape, rng, 1.0)
    cover, _ = canvas.coverage(shape)
    name = f"{subtype}_{seed:08x}"
    albedo = pipe_textures.to_uint8(painted.rgb, rng)
    normal = pipe_textures.encode_normal(painted.sx, painted.sy)
    mask = np.repeat(np.round(255 * cover).astype(np.uint8)[..., None], 3, 2)
    for kind, image in (("albedo", albedo), ("normal", normal), ("mask", mask)):
        pipe_textures.save_png(Path(folder) / f"{name}_{kind}.png", image)
    if shape.lines:
        vector = {"polylines_mm": [{"points": np.round(p, 3).tolist(),
                                    "widths": np.round(w, 3).tolist()} for p, w in shape.lines]}
    else:
        vector = {"outlines_mm": [{"points": np.round(r, 3).tolist(), "island": k, "hole": j > 0}
                                  for k, island in enumerate(shape.islands)
                                  for j, r in enumerate(island)]}
    paths.write_text(Path(folder) / f"{name}.json", to_json({
        "class": cls, "subtype": subtype, "seed": seed, "texel_mm": round(size, 4),
        "origin_px": [round(-canvas.x0 / size, 3), round(canvas.y1 / size, 3)],
        "length_mm": round(shape.length_mm, 2), "width_max_mm": round(shape.width_max_mm, 3),
        "area_mm2": round(shape.area_mm2(), 2), "visual_only": True, **vector}))
    lit = pipe_textures.shade(albedo, normal)
    scale = min(1.0, 300 / lit.shape[1], 220 / lit.shape[0])
    return name, f"{shape.length_mm:.0f} mm", cv2.resize(lit, None, fx=scale, fy=scale,
                                                         interpolation=cv2.INTER_AREA)


def generate_library(kind: str, out: Path | str | None = None, count: int = 4, seed: int = 1,
                     workers: int = WORKERS, log: Callable[[str], None] = lambda text: None
                     ) -> Path:
    """Write stand-alone assets to ``simulation/assets/<kind>/generated``.

    ``cracks`` and ``corrosion``: ``count`` assets per subtype (albedo, normal map, mask, vector
    shape in mm).  ``seabed``: tileable sand, rock and seagrass textures plus a few rock and plant
    meshes.  The pipelines do not use these files, every pipeline paints its own defects.
    """
    out = Path(out) if out else paths.simulation_root() / "assets" / kind / "generated"
    _prepare_folder(out, ("assets", "preview.png"), "library.json")
    folder = out / "assets"
    folder.mkdir()
    rng = np.random.default_rng([seed, len(kind)])
    if kind == "seabed":
        for name, painter, *args in (("sand", seabed.sand_texture, 2048, 2400.0),
                                     ("rock", seabed.rock_texture),
                                     ("plant", seabed.plant_texture)):
            albedo, normal = painter(int(rng.integers(2 ** 31)), *args)
            pipe_textures.save_png(folder / f"{name}_albedo.png", albedo)
            pipe_textures.save_png(folder / f"{name}_normal.png", normal)
        for k in range(count):
            objio.write_obj(folder / f"rock_{k:02d}.obj",
                            seabed.rock_mesh(rng, rng.uniform(0.1, 0.5)))
            objio.write_obj(folder / f"plant_{k:02d}.obj",
                            seabed.plant_mesh(rng, rng.uniform(0.12, 0.3)))
        log(f"3 texture pairs and {2 * count} meshes")
        return _finish_library(out, kind, seed)
    cls = LIBRARIES[kind]
    subtypes = defects.CRACK_SUBTYPES if cls == "crack" else defects.CORROSION_SUBTYPES
    coatings = list(pipe_textures.COATINGS)
    tasks = [(cls, subtype, int(rng.integers(1, 2 ** 31 - 1)), str(folder),
              coatings[(i + k) % len(coatings)], (0.25, 0.33), 1024)
             for i, subtype in enumerate(subtypes) for k in range(count)]
    with _Workers(max(1, min(int(workers), WORKERS)), log) as pool:
        entries = pool.map(_library_asset, tasks)
    pipe_textures.save_png(out / "preview.png", _contact_sheet(entries, max(count, 2)), 9)
    log(f"{len(tasks)} assets")
    return _finish_library(out, kind, seed)


def _finish_library(out: Path, kind: str, seed: int) -> Path:
    paths.write_text(out / "library.json", to_json({
        "generator_version": GENERATOR_VERSION, "complete": True, "kind": kind, "seed": seed,
        "files": sorted(p.name for p in (out / "assets").iterdir())}))
    return out


def _catalog(layout: Layout, writer: Writer, data_root: Path, sections: list[dict],
             joints: list[dict], entries: dict[str, dict], tiles: list[dict], clutter: list[dict]
             ) -> dict:
    preset, surface = layout.preset, layout.surface
    c, tangent, _, _ = (a[0] for a in surface.frame(np.array([0.0])))
    heading = math.degrees(math.atan2(tangent[1], tangent[0]))
    slope, radius = layout.axis.slope_and_radius()
    s = surface.polyline(0.5)
    xy = surface.frame(s)[0][:, :2]
    straights = {sec.element for sec in layout.sections if sec.kind == "straight"}
    found = [entries[i.name] for i in layout.items]
    free = sum(1 for sec in sections if not sec["defects"])
    return {
        "name": preset["name"], "seed": int(preset["seed"]), "generator_version": GENERATOR_VERSION,
        "preset_digest": preset_digest(preset), "length_m": round(surface.length, 4),
        "diameter_m": 2 * layout.radius, "water_depth_m": float(preset["water_depth_m"]),
        "start_frame": {"x": round(float(c[0]), 5) + 0.0, "y": round(float(c[1]), 5) + 0.0,
                        "z": round(float(c[2]), 5), "heading_deg": round(heading, 5) + 0.0},
        "route": {
            "straights": len(straights),
            "elbows_deg": [sec["angle_deg"] for sec in sections if sec["kind"] == "elbow"],
            "bend_radius_m": float(preset["pipe"]["bend_radius_m"]),
            "max_slope_deg": round(math.degrees(slope), 3),
            "min_vertical_radius_m": round(radius, 1),
            "min_self_distance_m": round(min(centerline.self_distance(xy, s, 45.0), 1e6), 2)
            if surface.length > 60 else None,
            "axis_depth_m": [round(float(v), 3) for v in np.percentile(surface.frame(s)[0][:, 2],
                                                                       (0, 100))]},
        "sections": sections, "defects": found,
        "distractors": joints + [entries[i.name] for i in layout.stains],
        "burial": {"nominal_fraction": float(preset["burial"]["nominal"]),
                   "requested_range": list(preset["burial"]["limits"]),
                   "requested_stretches": preset["burial"].get("stretches") or [],
                   "method": "planes across the pipe intersected with the seabed triangles",
                   "measured": layout.burial.statistics()},
        "seabed": {"tiles": tiles, "texture_tile_m": float(preset["textures"]["sand_tile_m"])},
        "clutter": clutter,
        "statistics": {
            "bodies": writer.bodies, "triangles": sum(writer.triangles.values()),
            "triangles_by_group": dict(sorted(writer.triangles.items())),
            "sections_without_defect": free, "share_without_defect": round(free / len(sections), 4),
            "defects_by_subtype": {
                f"{cls}/{sub}": n for cls in ("crack", "corrosion")
                for sub, n in sorted(preset["defects"][cls].items()) if n},
            "textures": texture_statistics(data_root, writer.root)
            if writer.textures else None},
        "notes": "Defects are visual only: they carry no verified structural damage depth.",
    }
