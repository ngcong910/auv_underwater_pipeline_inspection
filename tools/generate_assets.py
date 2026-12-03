#!/usr/bin/env python3
"""Procedural generator for the upgraded MOLA AUV deep-sea pipeline inspection scenario.

Generates all 3D OBJ meshes (with outward winding, UVs, and smooth normals),
high-resolution 3-channel RGB PBR albedo + normal textures, 16-bit bathymetry
heightmap terrain, animated marine life & gas-leak bubble trajectories,
Stonefish scenario XML files, and ground-truth YAML files.

Original Stonefish sources and original scenarios (ocean.scn, pipeline.scn,
corals.scn, mola_auv.scn) are left completely untouched.

Usage:
    python tools/generate_assets.py [--seed 42] [--tex-scale 1.0]
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import yaml


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = (
    REPO_ROOT
    / "simulation"
    / "mbari_vehicles_sim"
    / "stonefish_ws"
    / "src"
    / "MOLA_AUV"
    / "mola_auv_sim"
)
DATA_DIR = PKG_DIR / "data"
SCENARIOS_DIR = PKG_DIR / "scenarios"
CONFIG_DIR = REPO_ROOT / "config"


# ---------------------------------------------------------------------------
# Vectorized procedural noise & PBR texture helpers (always 3-channel RGB!)
# ---------------------------------------------------------------------------
def value_noise_2d(
    h: int, w: int, grid_y: int, grid_x: int, rng: np.random.Generator, tileable: bool = True
) -> np.ndarray:
    """Smooth bilinear/cosine-interpolated 2D value noise in [0, 1]."""
    base = rng.random((grid_y, grid_x), dtype=np.float32)
    ys = np.linspace(0, grid_y, h, endpoint=False, dtype=np.float32)
    xs = np.linspace(0, grid_x, w, endpoint=False, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    fy = ys - y0
    fx = xs - x0
    # Smoothstep
    fy = fy * fy * (3.0 - 2.0 * fy)
    fx = fx * fx * (3.0 - 2.0 * fx)
    if tileable:
        y1 = (y0 + 1) % grid_y
        x1 = (x0 + 1) % grid_x
    else:
        y1 = np.minimum(y0 + 1, grid_y - 1)
        x1 = np.minimum(x0 + 1, grid_x - 1)

    c00 = base[np.ix_(y0, x0)]
    c10 = base[np.ix_(y0, x1)]
    c01 = base[np.ix_(y1, x0)]
    c11 = base[np.ix_(y1, x1)]

    top = c00 * (1.0 - fx[None, :]) + c10 * fx[None, :]
    bot = c01 * (1.0 - fx[None, :]) + c11 * fx[None, :]
    return top * (1.0 - fy[:, None]) + bot * fy[:, None]


def fbm_2d(
    h: int,
    w: int,
    rng: np.random.Generator,
    base_grid: Tuple[int, int] = (8, 8),
    octaves: int = 5,
    tileable: bool = True,
) -> np.ndarray:
    """Multi-octave fractal Brownian motion in [0, 1]."""
    out = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    total_amp = 0.0
    gy, gx = base_grid
    for _ in range(octaves):
        out += amp * value_noise_2d(h, w, min(gy, h // 2), min(gx, w // 2), rng, tileable)
        total_amp += amp
        amp *= 0.5
        gy *= 2
        gx *= 2
    out /= max(total_amp, 1e-6)
    return np.clip(out, 0.0, 1.0)


def height_to_normal(height: np.ndarray, strength: float = 3.5) -> np.ndarray:
    """Convert scalar heightfield [0, 1] to tangent-space RGB normal map uint8."""
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * strength
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * strength
    nx = -dx
    ny = -dy
    nz = np.ones_like(height, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    rgb = np.stack([nx / norm * 0.5 + 0.5, ny / norm * 0.5 + 0.5, nz / norm * 0.5 + 0.5], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def save_rgb(path: Path, arr: np.ndarray) -> None:
    """Save 3-channel RGB uint8 PNG (avoids Stonefish 4-channel texture warnings)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    Image.fromarray(arr_u8, mode="RGB").save(path, compress_level=4)


# ---------------------------------------------------------------------------
# OBJ Mesh Builder (guarantees outward winding, UVs, and smooth normals)
# ---------------------------------------------------------------------------
class MeshBuilder:
    """Simple procedural triangle mesh builder with OBJ export."""

    def __init__(self) -> None:
        self.verts: List[Tuple[float, float, float]] = []
        self.uvs: List[Tuple[float, float]] = []
        self.norms: List[Tuple[float, float, float]] = []
        self.faces: List[Tuple[int, int, int]] = []  # 1-based vertex/uv/norm indices

    def add_vertex(
        self,
        pos: Tuple[float, float, float],
        uv: Tuple[float, float],
        norm: Tuple[float, float, float],
    ) -> int:
        nx, ny, nz = norm
        ln = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
        self.verts.append(pos)
        self.uvs.append(uv)
        self.norms.append((nx / ln, ny / ln, nz / ln))
        return len(self.verts)

    def add_tri(self, i0: int, i1: int, i2: int) -> None:
        self.faces.append((i0, i1, i2))

    def add_quad(self, i0: int, i1: int, i2: int, i3: int) -> None:
        """Add CCW quad (i0, i1, i2, i3)."""
        self.faces.append((i0, i1, i2))
        self.faces.append((i0, i2, i3))

    def add_box(
        self,
        center: Tuple[float, float, float],
        size: Tuple[float, float, float],
        uv_scale: float = 1.0,
    ) -> None:
        """Add an axis-aligned box with outward-facing normals and UVs."""
        cx, cy, cz = center
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        faces_spec = [
            # (+X)
            ((1, 0, 0), [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)], (size[1], size[2])),
            # (-X)
            ((-1, 0, 0), [(-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz)], (size[1], size[2])),
            # (+Y)
            ((0, 1, 0), [(hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz)], (size[0], size[2])),
            # (-Y)
            ((0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)], (size[0], size[2])),
            # (+Z)
            ((0, 0, 1), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)], (size[0], size[1])),
            # (-Z)
            ((0, 0, -1), [(-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz)], (size[0], size[1])),
        ]
        for n, pts, (su, sv) in faces_spec:
            u = su * uv_scale
            v = sv * uv_scale
            uvs = [(0.0, 0.0), (u, 0.0), (u, v), (0.0, v)]
            ids = [
                self.add_vertex((cx + px, cy + py, cz + pz), uv, n)
                for (px, py, pz), uv in zip(pts, uvs)
            ]
            # Verify winding against normal n
            p0 = np.array(self.verts[ids[0] - 1])
            p1 = np.array(self.verts[ids[1] - 1])
            p2 = np.array(self.verts[ids[2] - 1])
            if np.dot(np.cross(p1 - p0, p2 - p0), np.array(n)) < 0:
                self.add_quad(ids[0], ids[3], ids[2], ids[1])
            else:
                self.add_quad(ids[0], ids[1], ids[2], ids[3])

    def add_cylinder_x(
        self,
        x0: float,
        x1: float,
        r0: float,
        r1: float,
        cy: float = 0.0,
        cz: float = 0.0,
        n_rad: int = 32,
        n_ax: int = 4,
        caps: bool = True,
        u_repeat: float = 1.0,
        v_repeat: float = 1.0,
    ) -> None:
        """Add a frustum/cylinder along the X axis with outward CCW faces."""
        rings: List[List[int]] = []
        slope = (r0 - r1) / max(abs(x1 - x0), 1e-6)
        for ia in range(n_ax + 1):
            t = ia / n_ax
            x = x0 + (x1 - x0) * t
            r = r0 + (r1 - r0) * t
            ring: List[int] = []
            for ir in range(n_rad + 1):
                u_frac = ir / n_rad
                ang = 2.0 * math.pi * u_frac
                ca, sa = math.cos(ang), math.sin(ang)
                pos = (x, cy + r * ca, cz + r * sa)
                norm = (slope, ca, sa)
                ring.append(self.add_vertex(pos, (t * u_repeat, u_frac * v_repeat), norm))
            rings.append(ring)

        for ia in range(n_ax):
            for ir in range(n_rad):
                a = rings[ia][ir]
                b = rings[ia + 1][ir]
                c = rings[ia + 1][ir + 1]
                d = rings[ia][ir + 1]
                # Outward normal for cylinder along +X: cross(dX, dTheta) = (+1,0,0) x (0,-sin,cos) = (0,-cos,-sin) -> reverse!
                self.add_quad(a, d, c, b)

        if caps:
            # Cap at x0 (normal -X)
            if r0 > 1e-5:
                c0 = self.add_vertex((x0, cy, cz), (0.5, 0.5), (-1.0, 0.0, 0.0))
                cap0 = [
                    self.add_vertex(
                        (x0, cy + r0 * math.cos(2 * math.pi * ir / n_rad), cz + r0 * math.sin(2 * math.pi * ir / n_rad)),
                        (0.5 + 0.5 * math.cos(2 * math.pi * ir / n_rad), 0.5 + 0.5 * math.sin(2 * math.pi * ir / n_rad)),
                        (-1.0, 0.0, 0.0),
                    )
                    for ir in range(n_rad + 1)
                ]
                for ir in range(n_rad):
                    self.add_tri(c0, cap0[ir], cap0[ir + 1])
            # Cap at x1 (normal +X)
            if r1 > 1e-5:
                c1 = self.add_vertex((x1, cy, cz), (0.5, 0.5), (1.0, 0.0, 0.0))
                cap1 = [
                    self.add_vertex(
                        (x1, cy + r1 * math.cos(2 * math.pi * ir / n_rad), cz + r1 * math.sin(2 * math.pi * ir / n_rad)),
                        (0.5 + 0.5 * math.cos(2 * math.pi * ir / n_rad), 0.5 + 0.5 * math.sin(2 * math.pi * ir / n_rad)),
                        (1.0, 0.0, 0.0),
                    )
                    for ir in range(n_rad + 1)
                ]
                for ir in range(n_rad):
                    self.add_tri(c1, cap1[ir + 1], cap1[ir])

    def add_cylinder_z(
        self,
        cx: float,
        cy: float,
        z0: float,
        z1: float,
        r: float,
        n_rad: int = 20,
    ) -> None:
        """Add vertical cylinder along Z axis."""
        rings = []
        for iz, z in enumerate((z0, z1)):
            ring = []
            for ir in range(n_rad + 1):
                ang = 2.0 * math.pi * ir / n_rad
                ca, sa = math.cos(ang), math.sin(ang)
                ring.append(self.add_vertex((cx + r * ca, cy + r * sa, z), (ir / n_rad, float(iz)), (ca, sa, 0.0)))
            rings.append(ring)
        for ir in range(n_rad):
            self.add_quad(rings[0][ir], rings[0][ir + 1], rings[1][ir + 1], rings[1][ir])
        # Caps
        c0 = self.add_vertex((cx, cy, z0), (0.5, 0.5), (0, 0, -1))
        c1 = self.add_vertex((cx, cy, z1), (0.5, 0.5), (0, 0, 1))
        for ir in range(n_rad):
            self.add_tri(c0, rings[0][ir + 1], rings[0][ir])
            self.add_tri(c1, rings[1][ir], rings[1][ir + 1])

    def add_sphere(
        self,
        center: Tuple[float, float, float],
        rx: float,
        ry: float,
        rz: float,
        n_lon: int = 16,
        n_lat: int = 10,
    ) -> None:
        """Add a UV ellipsoid with outward normals."""
        cx, cy, cz = center
        grid = []
        for il in range(n_lat + 1):
            v = il / n_lat
            phi = -0.5 * math.pi + math.pi * v
            cp, sp = math.cos(phi), math.sin(phi)
            row = []
            for io in range(n_lon + 1):
                u = io / n_lon
                th = 2.0 * math.pi * u
                ct, st = math.cos(th), math.sin(th)
                px, py, pz = cx + rx * cp * ct, cy + ry * cp * st, cz + rz * sp
                nx, ny, nz = cp * ct / max(rx, 1e-5), cp * st / max(ry, 1e-5), sp / max(rz, 1e-5)
                row.append(self.add_vertex((px, py, pz), (u, v), (nx, ny, nz)))
            grid.append(row)
        for il in range(n_lat):
            for io in range(n_lon):
                a, b = grid[il][io], grid[il][io + 1]
                c, d = grid[il + 1][io + 1], grid[il + 1][io]
                if il > 0:
                    self.add_tri(a, b, c)
                if il < n_lat - 1:
                    self.add_tri(a, c, d)

    def write_obj(self, path: Path) -> int:
        """Write OBJ file and return face count."""
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"# Procedurally generated by tools/generate_assets.py ({len(self.faces)} tris)\n"]
        for x, y, z in self.verts:
            lines.append(f"v {x:.5f} {y:.5f} {z:.5f}\n")
        for u, v in self.uvs:
            lines.append(f"vt {u:.5f} {v:.5f}\n")
        for nx, ny, nz in self.norms:
            lines.append(f"vn {nx:.5f} {ny:.5f} {nz:.5f}\n")
        for a, b, c in self.faces:
            lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")
        path.write_text("".join(lines), encoding="utf-8")
        return len(self.faces)


# ---------------------------------------------------------------------------
# 1. Pipeline centerline & complex 3D route design
# ---------------------------------------------------------------------------
class PipelineRoute:
    """Piecewise 3D subsea pipeline corridor (length ~82 m, bends, buried & free-span zones)."""

    def __init__(self, base_seabed_z: float = 30.0) -> None:
        self.base_seabed_z = base_seabed_z
        # Segment definitions: (length_m, yaw_deg, pitch_deg, tag)
        #NED: +X North/Forward, +Y East/Right, +Z Down.
        # Slight positive pitch means sloping downward (deeper +Z) when pitch_ned = -pitch?
        # Keep direction explicit: dir = (cos(slope)*cos(yaw), cos(slope)*sin(yaw), sin(slope))
        self.spec = [
            (7.5,   0.0,  0.0, "start_straight"),
            (7.5,   0.0,  0.5, "straight_2"),
            (7.0,   6.0,  0.5, "gentle_right_1"),
            (7.5,  16.0,  1.0, "bend_right_leak"),     # active gas-leak crack here!
            (8.0,  16.0,  0.0, "buried_section"),      # partially buried by sand drift!
            (7.5,   2.0,  1.5, "mid_valve_approach"),  # Midline Valve Skid near end
            (8.0, -14.0,  1.5, "bend_left_slope"),     # descending into scour basin
            (7.5, -22.0,  0.0, "freespan_section"),    # scoured free-span + crossing bridge
            (7.5, -14.0, -1.5, "climb_out"),
            (7.0,  -2.0, -1.0, "bend_back"),
            (7.0,   4.0,  0.0, "end_manifold_approach"),
        ]
        self.segments: List[Dict] = []
        self.joints: List[Dict] = []
        self.total_length = 0.0
        self._build()

    def _build(self) -> None:
        p = np.array([2.0, 0.0, self.base_seabed_z - 0.30], dtype=np.float64)
        s = 0.0
        self.joints.append({"s": 0.0, "pos": p.copy(), "yaw_rad": 0.0, "slope_rad": 0.0})
        for idx, (length, yaw_deg, slope_deg, tag) in enumerate(self.spec):
            yaw = math.radians(yaw_deg)
            slope = math.radians(slope_deg)
            d = np.array(
                [math.cos(slope) * math.cos(yaw), math.cos(slope) * math.sin(yaw), math.sin(slope)],
                dtype=np.float64,
            )
            p_end = p + d * length
            mid = 0.5 * (p + p_end)
            self.segments.append(
                {
                    "index": idx,
                    "tag": tag,
                    "s_start": s,
                    "s_end": s + length,
                    "length": length,
                    "p_start": p.copy(),
                    "p_end": p_end.copy(),
                    "p_mid": mid.copy(),
                    "dir": d.copy(),
                    "yaw_rad": yaw,
                    "slope_rad": slope,
                    # Stonefish ZYX: R_z(yaw)*R_y(pitch)*(1,0,0) = (cos p cos y, cos p sin y, -sin p)
                    # So to align local +X with d (which has z = +sin(slope)), pitch = -slope!
                    "sf_rpy": (0.0, -slope, yaw),
                }
            )
            s += length
            p = p_end
            self.joints.append({"s": s, "pos": p.copy(), "yaw_rad": yaw, "slope_rad": slope})
        self.total_length = s

    def sample(self, s_query: float) -> Tuple[np.ndarray, float, float, Dict]:
        """Return (pos_xyz, yaw_rad, slope_rad, segment_dict) at arc-length s_query."""
        s_clamped = max(0.0, min(self.total_length - 1e-6, s_query))
        for seg in self.segments:
            if seg["s_start"] <= s_clamped <= seg["s_end"] + 1e-6:
                u = (s_clamped - seg["s_start"]) / seg["length"]
                pos = seg["p_start"] + u * (seg["p_end"] - seg["p_start"])
                return pos, seg["yaw_rad"], seg["slope_rad"], seg
        seg = self.segments[-1]
        return seg["p_end"].copy(), seg["yaw_rad"], seg["slope_rad"], seg

    def dense_points(self, step: float = 0.5) -> np.ndarray:
        """Return Nx3 array of points along centerline."""
        pts = [self.sample(s)[0] for s in np.arange(0.0, self.total_length + 0.01, step)]
        return np.array(pts, dtype=np.float64)

    def distance_and_nearest(self, x: float, y: float) -> Tuple[float, float, np.ndarray]:
        """Return (min_2d_dist, nearest_s, nearest_pos) for world (x, y)."""
        best_d2 = 1e18
        best_s = 0.0
        best_p = self.segments[0]["p_start"]
        for seg in self.segments:
            a = seg["p_start"][:2]
            b = seg["p_end"][:2]
            ab = b - a
            t = float(np.clip(np.dot(np.array([x, y]) - a, ab) / (np.dot(ab, ab) + 1e-12), 0.0, 1.0))
            q = seg["p_start"] + t * (seg["p_end"] - seg["p_start"])
            d2 = (x - q[0]) ** 2 + (y - q[1]) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_s = seg["s_start"] + t * seg["length"]
                best_p = q
        return math.sqrt(best_d2), best_s, best_p


# ---------------------------------------------------------------------------
# 2. Bathymetry Heightmap Generator (160m x 160m, 513x513, 16-bit PNG)
# ---------------------------------------------------------------------------
def build_bathymetry(route: PipelineRoute, rng: np.random.Generator) -> Dict:
    """Create 16-bit PNG seabed terrain matching pipeline route (canyon, burial mound, free-span scour)."""
    w = h = 513
    full_size = 160.0
    scale = full_size / (w - 1)  # 0.3125 m/px
    # Center terrain around the pipeline bounding box
    pts = route.dense_points(1.0)
    cx = float(0.5 * (pts[:, 0].min() + pts[:, 0].max()))
    cy = float(0.5 * (pts[:, 1].min() + pts[:, 1].max()))

    # Grid world coordinates: j -> X, i -> Y (matches OpenGLContent::BuildTerrain!)
    xs = cx + (np.arange(w, dtype=np.float32) * scale - full_size * 0.5)
    ys = cy + (np.arange(h, dtype=np.float32) * scale - full_size * 0.5)
    XX, YY = np.meshgrid(xs, ys)

    # Compute distance & nearest pipeline point for every grid pixel (vectorized over segments)
    min_d2 = np.full((h, w), 1e18, dtype=np.float32)
    near_z = np.full((h, w), route.base_seabed_z, dtype=np.float32)
    near_s = np.zeros((h, w), dtype=np.float32)
    for seg in route.segments:
        ax, ay, az = seg["p_start"]
        bx, by, bz = seg["p_end"]
        abx, aby = bx - ax, by - ay
        ab2 = abx * abx + aby * aby + 1e-9
        t = np.clip(((XX - ax) * abx + (YY - ay) * aby) / ab2, 0.0, 1.0)
        qx = ax + t * abx
        qy = ay + t * aby
        qz = az + t * (bz - az)
        d2 = (XX - qx) ** 2 + (YY - qy) ** 2
        mask = d2 < min_d2
        min_d2 = np.where(mask, d2, min_d2)
        near_z = np.where(mask, qz, near_z)
        near_s = np.where(mask, seg["s_start"] + t * seg["length"], near_s)
    dist = np.sqrt(min_d2)

    # Base seabed sits 0.28 m below pipe center along corridor
    z_world = near_z + 0.28

    # Natural sand ripples + macro underwater hills (higher ridges flanking the corridor!)
    macro = (fbm_2d(h, w, rng, (6, 6), octaves=4, tileable=False) - 0.5) * 2.4
    ripples = 0.07 * np.sin(XX * 1.1 + YY * 0.65 + 2.5 * fbm_2d(h, w, rng, (4, 4), 2, False))
    corridor_blend = np.clip((dist - 1.6) / 6.0, 0.0, 1.0)
    corridor_blend = corridor_blend * corridor_blend * (3.0 - 2.0 * corridor_blend)

    # Flanking canyon ridges (shallower = smaller Z!) at 6-18 m off-axis
    canyon_ridge = -1.75 * np.exp(-((dist - 10.5) ** 2) / 36.0)
    z_world = z_world + corridor_blend * (macro + canyon_ridge) + ripples * (0.3 + 0.7 * corridor_blend)

    # Special feature A: BURIAL SAND DRIFT MOUND over Segment 4 ("buried_section", s in 29.5..37.5)
    buried_seg = next(s for s in route.segments if s["tag"] == "buried_section")
    s_b0, s_b1 = buried_seg["s_start"], buried_seg["s_end"]
    s_bc = 0.5 * (s_b0 + s_b1)
    burial_env = np.exp(-((near_s - s_bc) ** 2) / (2.6 ** 2)) * np.exp(-(dist ** 2) / (2.2 ** 2))
    # Raise sand by 0.34 m (so seabed rises to pipe center + 0.06m -> ~55% of pipe buried!)
    z_world -= 0.34 * burial_env

    # Special feature B: SCOURED FREE-SPAN PIT under Segment 7 ("freespan_section", s in 53..60.5)
    fs_seg = next(s for s in route.segments if s["tag"] == "freespan_section")
    s_f0, s_f1 = fs_seg["s_start"], fs_seg["s_end"]
    s_fc = 0.5 * (s_f0 + s_f1)
    scour_env = np.exp(-((near_s - s_fc) ** 2) / (3.0 ** 2)) * np.exp(-(dist ** 2) / (3.4 ** 2))
    # Carve seabed 1.05 m deeper (+Z) creating dramatic 0.9+ m free-span gap under the pipe!
    z_world += 1.05 * scour_env

    # Smooth gently so triangles are crisp without jagged spikes
    z_world = gaussian_filter(z_world, sigma=1.1)

    # Clamp to [z_min, z_max] and encode into 16-bit PNG
    z_min = float(np.min(z_world)) - 0.10
    z_max = float(np.max(z_world)) + 0.10
    height_span = z_max - z_min
    # In Stonefish Terrain.cpp: heightfield = (1 - pixel/65535) * height_span
    # World Z = origin_z + heightfield - maxHeight_  (where maxHeight_ == height_span if min pixel == 0)
    # Set origin_z = z_min + height_span = z_max => World Z = z_min + (1 - pixel/65535) * height_span!
    norm_u16 = np.clip(1.0 - (z_world - z_min) / height_span, 0.0, 1.0)
    pixels_u16 = np.round(norm_u16 * 65535.0).astype(np.uint16)
    # Guarantee at least one 0 pixel at far corner so Stonefish maxHeight_ == height_span exactly!
    pixels_u16[0, 0] = 0
    pixels_u16[0, 1] = 65535

    hm_path = DATA_DIR / "seabed_extra" / "texture" / "seabed_height16.png"
    hm_path.parent.mkdir(parents=True, exist_ok=True)
    # Stonefish OpenGLContent sets global stbi_set_flip_vertically_on_load(true) before Terrain calls stbi_load_16,
    # so pre-flip vertically to align heightmap Y-axis with world NED +Y to millimeter accuracy!
    Image.fromarray(np.flipud(pixels_u16)).save(hm_path)

    def sample_z(x: float, y: float) -> float:
        jf = (x - (cx - full_size * 0.5)) / scale
        if_ = (y - (cy - full_size * 0.5)) / scale
        j0 = int(np.clip(math.floor(jf), 0, w - 2))
        i0 = int(np.clip(math.floor(if_), 0, h - 2))
        fj = float(np.clip(jf - j0, 0.0, 1.0))
        fi = float(np.clip(if_ - i0, 0.0, 1.0))
        v00 = float(z_world[i0, j0])
        v10 = float(z_world[i0, j0 + 1])
        v01 = float(z_world[i0 + 1, j0])
        v11 = float(z_world[i0 + 1, j0 + 1])
        return (v00 * (1 - fj) + v10 * fj) * (1 - fi) + (v01 * (1 - fj) + v11 * fj) * fi

    return {
        "cx": cx,
        "cy": cy,
        "origin_z": z_max,
        "scale": scale,
        "height_span": height_span,
        "z_min": z_min,
        "z_max": z_max,
        "sample_z": sample_z,
    }


# ---------------------------------------------------------------------------
# 3. High-Res PBR Texture Generation (4K seabed & pipeline, 2K defects, 1K fish/props)
# ---------------------------------------------------------------------------
def generate_all_textures(rng: np.random.Generator, tex_scale: float = 1.0) -> None:
    """Generate all procedural 3-channel RGB albedo & normal textures."""
    def sz(n: int) -> int:
        return max(256, int(round(n * tex_scale)))

    print("[ASSETS] Generating PBR textures...")

    # --- A. Seabed 4096x4096 (dark benthic sand + silt ripples + pebbles) ---
    sb = sz(2048 if tex_scale < 0.75 else 4096)
    n1 = fbm_2d(sb, sb, rng, (10, 10), octaves=5)
    n2 = fbm_2d(sb, sb, rng, (24, 24), octaves=4)
    yy, xx = np.mgrid[0:sb, 0:sb].astype(np.float32) / sb
    rip = 0.5 + 0.5 * np.sin(2.0 * math.pi * (xx * 18.0 + 0.25 * n1 * 6.0))
    pebbles = (fbm_2d(sb, sb, rng, (48, 48), octaves=3) > 0.68).astype(np.float32)
    silt_patch = np.clip((n1 - 0.42) * 3.0, 0.0, 1.0)
    h_seabed = np.clip(0.45 * rip + 0.40 * n2 + 0.15 * pebbles, 0.0, 1.0)

    sand_col = np.array([116, 112, 92], dtype=np.float32)
    silt_col = np.array([54, 58, 49], dtype=np.float32)
    peb_col = np.array([72, 70, 66], dtype=np.float32)
    albedo = sand_col * (1.0 - silt_patch[..., None]) + silt_col * silt_patch[..., None]
    albedo = albedo * (0.82 + 0.34 * h_seabed[..., None])
    albedo = albedo * (1.0 - 0.45 * pebbles[..., None]) + peb_col * (0.45 * pebbles[..., None])
    save_rgb(DATA_DIR / "seabed_extra" / "texture" / "seabed_albedo.png", albedo)
    save_rgb(DATA_DIR / "seabed_extra" / "texture" / "seabed_normal.png", height_to_normal(h_seabed, 4.5))

    # --- B. Dark Mud/Silt Mound 1024x1024 ---
    ms = sz(1024)
    hm = fbm_2d(ms, ms, rng, (8, 8), octaves=5)
    mud = np.stack([42 + 28 * hm, 46 + 26 * hm, 36 + 20 * hm], axis=-1)
    save_rgb(DATA_DIR / "seabed_extra" / "texture" / "mud_albedo.png", mud)
    save_rgb(DATA_DIR / "seabed_extra" / "texture" / "mud_normal.png", height_to_normal(hm, 5.0))

    # --- C. Basalt Rock with Mossy Biofilm 1024x1024 ---
    rs = sz(1024)
    hr = fbm_2d(rs, rs, rng, (6, 6), octaves=6)
    moss = np.clip((fbm_2d(rs, rs, rng, (10, 10), octaves=4) - 0.52) * 4.0, 0.0, 1.0)
    rock = np.stack([58 + 52 * hr, 60 + 50 * hr, 62 + 48 * hr], axis=-1)
    moss_col = np.array([46, 74, 42], dtype=np.float32)
    rock = rock * (1.0 - 0.65 * moss[..., None]) + moss_col * (0.65 * moss[..., None])
    save_rgb(DATA_DIR / "seabed_extra" / "texture" / "rock_albedo.png", rock)
    save_rgb(DATA_DIR / "seabed_extra" / "texture" / "rock_normal.png", height_to_normal(hr, 7.5))

    # --- D. Concrete Mattresses 1024x1024 ---
    cs = sz(1024)
    hc = fbm_2d(cs, cs, rng, (12, 12), octaves=5)
    algae = np.clip((fbm_2d(cs, cs, rng, (8, 8), octaves=3) - 0.55) * 3.5, 0.0, 1.0)
    conc = np.stack([112 + 44 * hc, 114 + 42 * hc, 108 + 38 * hc], axis=-1)
    conc = conc * (1.0 - 0.45 * algae[..., None]) + np.array([56, 78, 48]) * (0.45 * algae[..., None])
    save_rgb(DATA_DIR / "seabed_extra" / "texture" / "concrete_albedo.png", conc)
    save_rgb(DATA_DIR / "seabed_extra" / "texture" / "concrete_normal.png", height_to_normal(hc, 5.5))

    # --- E. Industrial Subsea Yellow Frame + Hazard Stripes 1024x1024 ---
    ys_sz = sz(1024)
    hy = fbm_2d(ys_sz, ys_sz, rng, (10, 10), octaves=4)
    gy, gx = np.mgrid[0:ys_sz, 0:ys_sz].astype(np.float32) / ys_sz
    grime = np.clip((hy - 0.55) * 3.0, 0.0, 1.0)
    iy = np.zeros((ys_sz, ys_sz, 3), dtype=np.float32)
    iy[..., 0] = 218 - 65 * grime
    iy[..., 1] = 172 - 58 * grime
    iy[..., 2] = 28 + 15 * grime
    # Subtle black hazard stripes along bottom band
    band = (gy > 0.82) & (gy < 0.94)
    stripe = (((gx * 16.0 + gy * 16.0) % 1.0) < 0.5) & band
    iy[stripe] = np.array([28, 30, 32], dtype=np.float32)
    save_rgb(DATA_DIR / "seabed_extra" / "texture" / "industrial_yellow_albedo.png", iy)
    save_rgb(DATA_DIR / "seabed_extra" / "texture" / "industrial_yellow_normal.png", height_to_normal(hy, 3.0))

    # --- F. Kelp & Gorgonian Sea-fan 512x512 ---
    ks = sz(512)
    hk = fbm_2d(ks, ks, rng, (6, 12), octaves=4)
    kelp = np.stack([42 + 28 * hk, 78 + 46 * hk, 34 + 22 * hk], axis=-1)
    save_rgb(DATA_DIR / "seabed_extra" / "texture" / "kelp_albedo.png", kelp)
    save_rgb(DATA_DIR / "seabed_extra" / "texture" / "kelp_normal.png", height_to_normal(hk, 4.0))

    # --- G. Pipeline Clean Coated Steel 4096x2048 ---
    pw, ph = sz(4096), sz(2048)
    hp = fbm_2d(ph, pw, rng, (12, 24), octaves=5)
    bio = np.clip((fbm_2d(ph, pw, rng, (8, 16), octaves=4) - 0.56) * 3.2, 0.0, 1.0)
    # Industrial anti-corrosion yellow-olive subsea pipe coating (gives strong contrast vs dark rust, black cracks, silver wear)
    base_pipe = np.zeros((ph, pw, 3), dtype=np.float32)
    base_pipe[..., 0] = 148 + 26 * hp
    base_pipe[..., 1] = 152 + 24 * hp
    base_pipe[..., 2] = 118 + 20 * hp
    # Subtle longitudinal weld seam & circumferential coating bands
    y_norm = np.linspace(0, 1, ph, dtype=np.float32)[:, None]
    x_norm = np.linspace(0, 1, pw, dtype=np.float32)[None, :]
    seam = np.exp(-((y_norm - 0.5) ** 2) / (0.004 ** 2))
    bands = 0.04 * np.sin(2.0 * math.pi * x_norm * 14.0)
    base_pipe *= (1.0 - 0.16 * seam[..., None] + bands[..., None])
    # Subtle dark algae grime on bottom/crevices
    base_pipe = base_pipe * (1.0 - 0.35 * bio[..., None]) + np.array([58, 72, 52]) * (0.35 * bio[..., None])
    h_pipe = np.clip(0.55 * hp + 0.35 * seam + 0.10 * bio, 0.0, 1.0)
    save_rgb(DATA_DIR / "pipeline" / "texture" / "pipe_clean_albedo.png", base_pipe)
    save_rgb(DATA_DIR / "pipeline" / "texture" / "pipe_clean_normal.png", height_to_normal(h_pipe, 3.2))

    # --- H. Pipe Flange & Sacrificial Anode 1024x1024 ---
    fs = sz(1024)
    hf = fbm_2d(fs, fs, rng, (10, 10), octaves=4)
    flange_rgb = np.stack([72 + 34 * hf, 76 + 32 * hf, 80 + 30 * hf], axis=-1)
    save_rgb(DATA_DIR / "pipeline" / "texture" / "pipe_flange_albedo.png", flange_rgb)
    save_rgb(DATA_DIR / "pipeline" / "texture" / "pipe_flange_normal.png", height_to_normal(hf, 5.0))

    anode_rgb = np.stack([182 + 42 * hf, 188 + 40 * hf, 196 + 38 * hf], axis=-1)
    save_rgb(DATA_DIR / "pipeline" / "texture" / "pipe_anode_albedo.png", anode_rgb)
    save_rgb(DATA_DIR / "pipeline" / "texture" / "pipe_anode_normal.png", height_to_normal(hf, 3.5))

    # --- I. Defect 1: CORROSION / RUST 2048x1024 (pitted orange-red-brown oxide crust) ---
    dw, dh = sz(2048), sz(1024)
    hc1 = fbm_2d(dh, dw, rng, (10, 20), octaves=5)
    hc2 = fbm_2d(dh, dw, rng, (28, 56), octaves=4)
    yy, xx = np.mgrid[0:dh, 0:dw].astype(np.float32)
    uy, ux = yy / dh, xx / dw
    rad = np.sqrt(((ux - 0.5) / 0.44) ** 2 + ((uy - 0.5) / 0.42) ** 2)
    mask_rust = np.clip(1.0 - (rad - 0.55 + 0.35 * (hc1 - 0.5)) * 2.6, 0.0, 1.0)
    rust_deep = np.array([142, 46, 18], dtype=np.float32)
    rust_bright = np.array([205, 86, 26], dtype=np.float32)
    pipe_bg = np.array([146, 150, 116], dtype=np.float32)
    rust_col = rust_deep * (1.0 - hc2[..., None]) + rust_bright * hc2[..., None]
    corr_rgb = pipe_bg * (1.0 - mask_rust[..., None]) + rust_col * mask_rust[..., None]
    # Add pitted cavities in normal map
    h_corr = np.clip(0.5 + 0.45 * mask_rust * (hc2 - 0.55), 0.0, 1.0)
    save_rgb(DATA_DIR / "pipeline" / "texture" / "pipe_corrosion_albedo.png", corr_rgb)
    save_rgb(DATA_DIR / "pipeline" / "texture" / "pipe_corrosion_normal.png", height_to_normal(h_corr, 9.0))

    # --- J. Defect 2: CRACK 2048x1024 (jagged branching dark fissure + deep groove normal) ---
    h_crk_bg = fbm_2d(dh, dw, rng, (10, 20), octaves=4)
    crk_rgb = np.zeros((dh, dw, 3), dtype=np.float32)
    crk_rgb[..., 0] = 142 + 20 * h_crk_bg
    crk_rgb[..., 1] = 146 + 18 * h_crk_bg
    crk_rgb[..., 2] = 114 + 16 * h_crk_bg
    groove = np.zeros((dh, dw), dtype=np.float32)

    # Generate jagged main crack + 2 branches across patch
    xs_line = np.arange(int(dw * 0.08), int(dw * 0.92))
    t_line = (xs_line - xs_line[0]) / max(len(xs_line) - 1, 1)
    y_main = dh * (
        0.50
        + 0.14 * np.sin(t_line * 8.5 + 0.4)
        + 0.06 * np.sin(t_line * 27.0)
        + 0.025 * np.cos(t_line * 61.0)
    )
    width_main = dh * (0.022 + 0.014 * np.sin(t_line * math.pi))
    for xi, ym, wm in zip(xs_line, y_main, width_main):
        y0 = max(0, int(ym - wm * 2.5))
        y1 = min(dh, int(ym + wm * 2.5) + 1)
        dy_px = np.abs(np.arange(y0, y1, dtype=np.float32) - ym)
        val = np.exp(-((dy_px / max(wm, 1.0)) ** 2) * 1.8)
        groove[y0:y1, xi] = np.maximum(groove[y0:y1, xi], val)

    # Secondary diagonal branch
    xs_br = np.arange(int(dw * 0.36), int(dw * 0.72))
    tb = (xs_br - xs_br[0]) / max(len(xs_br) - 1, 1)
    y_br0 = y_main[int(dw * 0.36) - xs_line[0]]
    y_br = y_br0 + dh * (0.24 * tb + 0.03 * np.sin(tb * 19.0))
    for xi, ym in zip(xs_br, y_br):
        wm = dh * 0.013 * (1.0 - 0.5 * ((xi - xs_br[0]) / max(len(xs_br), 1)))
        y0 = max(0, int(ym - wm * 2.5))
        y1 = min(dh, int(ym + wm * 2.5) + 1)
        dy_px = np.abs(np.arange(y0, y1, dtype=np.float32) - ym)
        groove[y0:y1, xi] = np.maximum(groove[y0:y1, xi], np.exp(-((dy_px / max(wm, 1.0)) ** 2) * 2.0))

    # Dark fissure core + faint rust staining right along crack lips
    lip = np.clip(gaussian_filter(groove, sigma=dh * 0.018) * 1.4 - groove, 0.0, 1.0)
    crk_rgb = crk_rgb * (1.0 - 0.5 * lip[..., None]) + np.array([108, 62, 34]) * (0.5 * lip[..., None])
    crk_rgb = crk_rgb * (1.0 - 0.94 * groove[..., None]) + np.array([8, 9, 10]) * (0.94 * groove[..., None])
    h_crk = np.clip(0.70 + 0.12 * h_crk_bg - 0.68 * groove, 0.0, 1.0)
    save_rgb(DATA_DIR / "pipeline" / "texture" / "pipe_crack_albedo.png", crk_rgb)
    save_rgb(DATA_DIR / "pipeline" / "texture" / "pipe_crack_normal.png", height_to_normal(h_crk, 12.0))

    # --- K. Defect 3: METAL WEAR / GOUGE 2048x1024 (bright exposed bare steel + scratches) ---
    hw = fbm_2d(dh, dw, rng, (12, 24), octaves=4)
    scratches = fbm_2d(dh, dw, rng, (64, 8), octaves=3)  # anisotropic axial scrape streaks
    rad_w = np.sqrt(((ux - 0.5) / 0.42) ** 2 + ((uy - 0.5) / 0.36) ** 2)
    mask_wear = np.clip(1.0 - (rad_w - 0.52 + 0.28 * (hw - 0.5)) * 3.0, 0.0, 1.0)
    steel_bare = np.stack([215 + 35 * scratches, 224 + 28 * scratches, 236 + 18 * scratches], axis=-1)
    wear_rgb = pipe_bg * (1.0 - mask_wear[..., None]) + steel_bare * mask_wear[..., None]
    h_wear = np.clip(0.55 - 0.25 * mask_wear + 0.20 * mask_wear * scratches, 0.0, 1.0)
    save_rgb(DATA_DIR / "pipeline" / "texture" / "pipe_wear_albedo.png", wear_rgb)
    save_rgb(DATA_DIR / "pipeline" / "texture" / "pipe_wear_normal.png", height_to_normal(h_wear, 7.0))

    # --- L. Fish & Marine Life Textures 1024x1024 ---
    fsz = sz(1024)
    fy, fx = np.mgrid[0:fsz, 0:fsz].astype(np.float32) / fsz
    scales = 0.5 + 0.5 * np.sin(fx * 90.0 * math.pi) * np.sin(fy * 45.0 * math.pi)
    fn = fbm_2d(fsz, fsz, rng, (8, 8), octaves=3)
    save_rgb(DATA_DIR / "fish" / "texture" / "fish_normal.png", height_to_normal(0.6 * scales + 0.4 * fn, 2.5))

    # Silver mackerel (blue-silver back, bright silver belly, eye near head u~0.85)
    back = np.clip((fy - 0.45) * 3.0, 0.0, 1.0)
    f_sil = np.stack(
        [
            188 - 88 * back + 20 * scales,
            204 - 55 * back + 18 * scales,
            218 - 18 * back + 14 * scales,
        ],
        axis=-1,
    )
    eye = ((fx - 0.84) ** 2 + (fy - 0.58) ** 2) < 0.0014
    f_sil[eye] = [18, 18, 22]
    save_rgb(DATA_DIR / "fish" / "texture" / "fish_silver_albedo.png", f_sil)

    # Striped snapper (golden-yellow & dark navy vertical bands)
    stripes = (np.sin(fx * 18.0 * math.pi) > 0.15).astype(np.float32)
    f_str = np.stack(
        [
            222 * (1 - 0.65 * stripes) + 18 * scales,
            175 * (1 - 0.62 * stripes) + 16 * scales,
            46 + 48 * stripes + 10 * scales,
        ],
        axis=-1,
    )
    f_str[eye] = [15, 15, 18]
    save_rgb(DATA_DIR / "fish" / "texture" / "fish_striped_albedo.png", f_str)

    # Deep-sea grouper (mottled reddish-brown spots)
    spots = (fbm_2d(fsz, fsz, rng, (16, 16), octaves=3) > 0.58).astype(np.float32)
    f_grp = np.stack(
        [118 - 44 * spots + 16 * fn, 82 - 28 * spots + 14 * fn, 64 - 22 * spots + 10 * fn], axis=-1
    )
    f_grp[eye] = [20, 20, 20]
    save_rgb(DATA_DIR / "fish" / "texture" / "fish_grouper_albedo.png", f_grp)

    # Manta ray (deep slate-blue dorsal with pale shoulder chevrons, white ventral)
    manta = np.stack([52 + 30 * fn, 64 + 34 * fn, 78 + 38 * fn], axis=-1)
    chev = (np.abs(fy - 0.5) > 0.16) & (np.abs(fy - 0.5) < 0.34) & (fx > 0.55) & (fx < 0.80)
    manta[chev] = manta[chev] * 0.4 + np.array([195, 205, 212]) * 0.6
    save_rgb(DATA_DIR / "fish" / "texture" / "manta_albedo.png", manta)

    # Reef shark (metallic grey dorsal, lighter counter-shaded belly)
    shark = np.stack([104 + 28 * fn, 114 + 28 * fn, 122 + 28 * fn], axis=-1)
    save_rgb(DATA_DIR / "fish" / "texture" / "shark_albedo.png", shark)


# ---------------------------------------------------------------------------
# 4. Procedural 3D Mesh Generation (Pipeline, Defects, Structures, Rocks, Marine Life)
# ---------------------------------------------------------------------------
def build_pipe_segment_mesh(length: float, radius: float = 0.25) -> MeshBuilder:
    mb = MeshBuilder()
    mb.add_cylinder_x(-length * 0.5, length * 0.5, radius, radius, n_rad=44, n_ax=8, caps=True, u_repeat=length / 3.0)
    return mb


def build_flange_mesh(r_pipe: float = 0.25, r_flange: float = 0.335, thick: float = 0.10) -> MeshBuilder:
    mb = MeshBuilder()
    # Main flange hub + outer ring
    mb.add_cylinder_x(-thick * 0.5, thick * 0.5, r_flange, r_flange, n_rad=36, n_ax=2, caps=True)
    mb.add_cylinder_x(-thick * 0.9, -thick * 0.5, r_pipe + 0.035, r_flange - 0.03, n_rad=24, n_ax=1, caps=False)
    mb.add_cylinder_x(thick * 0.5, thick * 0.9, r_flange - 0.03, r_pipe + 0.035, n_rad=24, n_ax=1, caps=False)
    # 12 bolts around the bolt circle
    r_bolt = 0.295
    for k in range(12):
        ang = 2.0 * math.pi * k / 12.0
        by, bz = r_bolt * math.cos(ang), r_bolt * math.sin(ang)
        mb.add_cylinder_x(-thick * 0.72, thick * 0.72, 0.015, 0.015, cy=by, cz=bz, n_rad=6, n_ax=1, caps=True)
    return mb


def build_anode_mesh(r_pipe: float = 0.25) -> MeshBuilder:
    mb = MeshBuilder()
    mb.add_cylinder_x(-0.22, -0.17, r_pipe + 0.004, r_pipe + 0.025, n_rad=32, n_ax=1, caps=False)
    mb.add_cylinder_x(-0.17, 0.17, r_pipe + 0.025, r_pipe + 0.025, n_rad=32, n_ax=2, caps=False)
    mb.add_cylinder_x(0.17, 0.22, r_pipe + 0.025, r_pipe + 0.004, n_rad=32, n_ax=1, caps=False)
    return mb


def build_defect_patch_mesh(length_ax: float, arc_rad: float, r_pipe: float = 0.25, offset: float = 0.007) -> MeshBuilder:
    """Build curved tapered wrap-around patch hugging the pipe (+offset mm radially, tucked rim -> zero z-fighting)."""
    mb = MeshBuilder()
    n_u, n_v = 16, 16
    grid = []
    for iv in range(n_v + 1):
        v = iv / n_v
        ang = -0.5 * arc_rad + arc_rad * v
        row = []
        for iu in range(n_u + 1):
            u = iu / n_u
            x = -0.5 * length_ax + length_ax * u
            # Smooth edge taper so patch border merges flush into pipe radius
            eu = min(u, 1.0 - u)
            ev = min(v, 1.0 - v)
            taper = min(1.0, min(eu, ev) / 0.14)
            r = (r_pipe - 0.001) + (offset + 0.001) * taper
            ca, sa = math.cos(ang), math.sin(ang)
            # Local frame: theta=0 is TOP of pipe (-Z in NED!), theta=+pi/2 is starboard (+Y)
            py = r * sa
            pz = -r * ca
            row.append(mb.add_vertex((x, py, pz), (u, v), (0.0, sa, -ca)))
        grid.append(row)
    for iv in range(n_v):
        for iu in range(n_u):
            a = grid[iv][iu]
            b = grid[iv][iu + 1]
            c = grid[iv + 1][iu + 1]
            d = grid[iv + 1][iu]
            # Check outward normal
            p0 = np.array(mb.verts[a - 1])
            p1 = np.array(mb.verts[b - 1])
            p2 = np.array(mb.verts[c - 1])
            n_ref = np.array(mb.norms[a - 1])
            if np.dot(np.cross(p1 - p0, p2 - p0), n_ref) < 0:
                mb.add_quad(a, d, c, b)
            else:
                mb.add_quad(a, b, c, d)
    return mb


def build_plet_manifold_mesh() -> MeshBuilder:
    """Detailed subsea PLET (Pipeline End Termination) structure."""
    mb = MeshBuilder()
    # Mudmat base plate (sits on seabed at local z=0)
    mb.add_box((0.0, 0.0, -0.08), (2.8, 2.4, 0.16), uv_scale=0.5)
    # 4 corner crash-frame posts (height 1.8m upward -> -Z)
    for sx in (-1.2, 1.2):
        for sy in (-1.0, 1.0):
            mb.add_box((sx, sy, -0.95), (0.14, 0.14, 1.75))
    # Top protection frame rails
    for sy in (-1.0, 1.0):
        mb.add_box((0.0, sy, -1.78), (2.54, 0.12, 0.12))
    for sx in (-1.2, 1.2):
        mb.add_box((sx, 0.0, -1.78), (0.12, 2.12, 0.12))
    # Diagonal bumper struts
    mb.add_box((-1.2, 0.0, -0.95), (0.10, 2.0, 0.10))
    mb.add_box((0.0, -1.0, -0.95), (2.4, 0.10, 0.10))
    mb.add_box((0.0, 1.0, -0.95), (2.4, 0.10, 0.10))
    # Internal manifold piping & valve actuator dome
    mb.add_cylinder_x(-1.0, 1.5, 0.28, 0.28, cy=0.0, cz=-0.38, n_rad=24, n_ax=2)
    mb.add_cylinder_z(0.0, 0.0, -1.25, -0.35, 0.22, n_rad=20)
    mb.add_cylinder_z(0.0, 0.0, -1.45, -1.25, 0.34, n_rad=20)  # valve wheel
    # ROV hot-stab control panel on starboard side
    mb.add_box((0.2, 0.92, -1.15), (0.8, 0.08, 0.55))
    return mb


def build_valve_skid_mesh() -> MeshBuilder:
    """Midline subsea isolation valve skid (open-top ROV/AUV inspection access frame)."""
    mb = MeshBuilder()
    # Side mudmats (clear of pipe center)
    mb.add_box((0.0, -1.05, -0.07), (2.4, 0.7, 0.14))
    mb.add_box((0.0, 1.05, -0.07), (2.4, 0.7, 0.14))
    # Side crash frames (open-top corridor so AUV flies cleanly above the valve!)
    for sx in (-1.05, 1.05):
        mb.add_box((sx, -1.25, -0.68), (0.14, 0.14, 1.25))
        mb.add_box((sx, 1.25, -0.68), (0.14, 0.14, 1.25))
    mb.add_box((0.0, -1.25, -1.26), (2.24, 0.12, 0.12))
    mb.add_box((0.0, 1.25, -1.26), (2.24, 0.12, 0.12))
    mb.add_box((0.0, -1.25, -0.65), (2.24, 0.10, 0.10))
    mb.add_box((0.0, 1.25, -0.65), (2.24, 0.10, 0.10))
    # Central flanged gate-valve body + side-mounted ROV valve wheel
    mb.add_cylinder_x(-0.55, 0.55, 0.34, 0.34, cy=0.0, cz=-0.32, n_rad=24, n_ax=2)
    mb.add_cylinder_z(0.0, 0.72, -0.92, -0.32, 0.11, n_rad=16)
    mb.add_cylinder_z(0.0, 0.72, -1.02, -0.92, 0.26, n_rad=18)
    return mb


def build_end_manifold_mesh() -> MeshBuilder:
    """Large subsea Xmas-Tree / End Manifold at pipeline terminus."""
    mb = MeshBuilder()
    mb.add_box((0.0, 0.0, -0.10), (3.4, 3.0, 0.20), uv_scale=0.5)
    for sx in (-1.5, 1.5):
        for sy in (-1.3, 1.3):
            mb.add_box((sx, sy, -1.25), (0.18, 0.18, 2.3))
    for sy in (-1.3, 1.3):
        mb.add_box((0.0, sy, -2.35), (3.18, 0.14, 0.14))
        mb.add_box((0.0, sy, -1.25), (3.18, 0.12, 0.12))
    for sx in (-1.5, 1.5):
        mb.add_box((sx, 0.0, -2.35), (0.14, 2.78, 0.14))
    # Twin vertical Xmas tree columns + choke valves + acoustic beacon mast
    mb.add_cylinder_z(-0.5, -0.45, -2.0, -0.2, 0.28, n_rad=20)
    mb.add_cylinder_z(-0.5, 0.45, -2.0, -0.2, 0.28, n_rad=20)
    mb.add_cylinder_x(-1.6, 0.6, 0.30, 0.30, cy=0.0, cz=-0.45, n_rad=24, n_ax=2)
    mb.add_cylinder_z(0.7, 0.0, -2.8, -0.2, 0.10, n_rad=12)
    mb.add_sphere((0.7, 0.0, -2.92), 0.16, 0.16, 0.16, 12, 8)
    return mb


def build_mattress_mesh() -> MeshBuilder:
    """Articulated concrete pipe protection mattress draped across the pipeline."""
    mb = MeshBuilder()
    # 7 articulated concrete blocks hugging over r=0.25m pipe
    blocks = [
        (-1.15, -0.08, 0.38, 0.16),
        (-0.74, -0.12, 0.36, 0.18),
        (-0.36, -0.44, 0.34, 0.22),
        (0.00, -0.60, 0.40, 0.16),
        (0.36, -0.44, 0.34, 0.22),
        (0.74, -0.12, 0.36, 0.18),
        (1.15, -0.08, 0.38, 0.16),
    ]
    for by, bz, bw, bh in blocks:
        mb.add_box((0.0, by, bz), (1.35, bw, bh), uv_scale=0.8)
    return mb


def build_crossing_bridge_mesh() -> MeshBuilder:
    """Secondary umbilical/jumper pipe arching over the main pipeline on concrete piers."""
    mb = MeshBuilder()
    # Two concrete sleeper piers flanking the main pipe (y = +/- 1.4 m)
    mb.add_box((0.0, -1.5, -0.35), (0.8, 0.7, 0.70))
    mb.add_box((0.0, 1.5, -0.35), (0.8, 0.7, 0.70))
    # Crossing jumper pipe running along Y at z = -0.78 (high clearance over main pipe)
    # Build via segments rotated around Z: use boxes/cylinders along Y
    n_seg = 12
    for k in range(n_seg):
        y0 = -3.6 + k * (7.2 / n_seg)
        y1 = -3.6 + (k + 1) * (7.2 / n_seg)
        ym = 0.5 * (y0 + y1)
        arch = -0.18 - 0.65 * math.exp(-((ym / 1.5) ** 2))
        mb.add_box((0.0, ym, arch), (0.22, (y1 - y0) * 1.05, 0.22), uv_scale=1.5)
    return mb


def build_boulder_mesh(seed_val: int) -> MeshBuilder:
    """Organic faceted volcanic boulder mesh."""
    rng = np.random.default_rng(seed_val)
    mb = MeshBuilder()
    n_lon, n_lat = 18, 12
    # Random harmonic bumps
    freqs = rng.uniform(1.5, 4.5, size=(6, 3))
    phases = rng.uniform(0, 2 * math.pi, size=6)
    amps = rng.uniform(0.06, 0.16, size=6)
    rx, ry, rz = rng.uniform(0.85, 1.35), rng.uniform(0.80, 1.25), rng.uniform(0.55, 0.95)

    pts = np.zeros((n_lat + 1, n_lon + 1, 3), dtype=np.float64)
    for il in range(n_lat + 1):
        phi = -0.5 * math.pi + math.pi * (il / n_lat)
        cp, sp = math.cos(phi), math.sin(phi)
        for io in range(n_lon + 1):
            th = 2.0 * math.pi * (io / n_lon)
            dx, dy, dz = cp * math.cos(th), cp * math.sin(th), sp
            disp = 1.0
            for f, ph, a in zip(freqs, phases, amps):
                disp += a * math.sin(f[0] * dx + f[1] * dy + f[2] * dz + ph)
            pts[il, io] = (rx * disp * dx, ry * disp * dy, rz * disp * dz)
    # Flatten bottom slightly so it sits firmly in seabed
    pts[..., 2] = np.minimum(pts[..., 2], 0.25 * rz)

    grid = []
    for il in range(n_lat + 1):
        row = []
        for io in range(n_lon + 1):
            p = pts[il, io]
            row.append(mb.add_vertex((float(p[0]), float(p[1]), float(p[2])), (io / n_lon, il / n_lat), (float(p[0]), float(p[1]), float(p[2]))))
        grid.append(row)
    for il in range(n_lat):
        for io in range(n_lon):
            a, b = grid[il][io], grid[il][io + 1]
            c, d = grid[il + 1][io + 1], grid[il + 1][io]
            if il > 0:
                mb.add_tri(a, b, c)
            if il < n_lat - 1:
                mb.add_tri(a, c, d)
    return mb


def build_mud_mound_mesh() -> MeshBuilder:
    """Broad low benthic mud/silt mound."""
    mb = MeshBuilder()
    n_r, n_a = 10, 24
    rings = []
    for ir in range(n_r + 1):
        u = ir / n_r
        r = 1.8 * u
        # Smooth Gaussian dome rising in -Z (upward in NED!)
        z = -0.45 * math.exp(-(u * 2.1) ** 2) + 0.06
        ring = []
        for ia in range(n_a + 1):
            v = ia / n_a
            ang = 2.0 * math.pi * v
            wob = 1.0 + 0.12 * math.sin(3 * ang + 0.5) + 0.08 * math.cos(5 * ang)
            px, py = r * wob * math.cos(ang), r * wob * math.sin(ang)
            # Outward upward normal (-Z)
            ring.append(mb.add_vertex((px, py, z), (0.5 + 0.5 * u * math.cos(ang), 0.5 + 0.5 * u * math.sin(ang)), (0.25 * u * math.cos(ang), 0.25 * u * math.sin(ang), -1.0)))
        rings.append(ring)
    for ir in range(n_r):
        for ia in range(n_a):
            a, b = rings[ir][ia], rings[ir + 1][ia]
            c, d = rings[ir + 1][ia + 1], rings[ir][ia + 1]
            mb.add_quad(a, d, c, b)
    return mb


def build_kelp_cluster_mesh() -> MeshBuilder:
    """Multi-frond underwater kelp stalk cluster (rises upward in -Z)."""
    mb = MeshBuilder()
    stalks = [
        (0.0, 0.0, 2.2, 0.0, 0.14),
        (0.18, 0.12, 1.7, 1.1, 0.12),
        (-0.16, 0.14, 1.9, 2.3, 0.13),
        (0.08, -0.18, 1.5, 3.8, 0.11),
        (-0.14, -0.10, 2.0, 5.1, 0.12),
    ]
    for ox, oy, h_tot, yaw, width in stalks:
        cy, sy = math.cos(yaw), math.sin(yaw)
        n_s = 10
        prev_l = prev_r = 0
        for i in range(n_s + 1):
            t = i / n_s
            z = -h_tot * t
            sway = 0.28 * math.sin(t * 4.2 + yaw) * t
            w = width * math.sin(t * math.pi * 0.92 + 0.08)
            cx = ox + sway * cy
            cyy = oy + sway * sy
            lx, ly = cx - w * sy, cyy + w * cy
            rx, ry = cx + w * sy, cyy - w * cy
            # Two-sided frond (front + back) so visible from all angles
            il = mb.add_vertex((lx, ly, z), (0.0, t), (cy, sy, -0.2))
            ir_ = mb.add_vertex((rx, ry, z), (1.0, t), (cy, sy, -0.2))
            if i > 0:
                mb.add_quad(prev_l, prev_r, ir_, il)
                mb.add_quad(prev_l, il, ir_, prev_r)
            prev_l, prev_r = il, ir_
    return mb


def build_fish_mesh(style: str = "silver") -> MeshBuilder:
    """Sculpted 3D fish mesh (head along +X, dorsal along -Z, ~450-650 tris)."""
    mb = MeshBuilder()
    if style == "silver":
        length, max_w, max_h = 0.34, 0.036, 0.068
    elif style == "striped":
        length, max_w, max_h = 0.30, 0.042, 0.095
    else:  # grouper
        length, max_w, max_h = 0.55, 0.085, 0.145

    n_x, n_r = 16, 14
    rings = []
    for ix in range(n_x + 1):
        t = ix / n_x  # 0=tail base (-0.5L), 1=nose (+0.5L)
        x = (t - 0.5) * length
        # Fusiform teardrop profile
        prof = math.sin(math.pi * (t ** 0.72))
        if t < 0.15:
            prof = max(prof, 0.18)
        rx = max_w * prof
        rz = max_h * prof
        ring = []
        for ir in range(n_r + 1):
            v = ir / n_r
            ang = 2.0 * math.pi * v
            py = rx * math.cos(ang)
            pz = -rz * math.sin(ang)  # sin>0 -> dorsal (-Z)
            ring.append(mb.add_vertex((x, py, pz), (t, 0.5 + 0.5 * math.sin(ang)), (0.0, math.cos(ang), -math.sin(ang))))
        rings.append(ring)

    for ix in range(n_x):
        for ir in range(n_r):
            a, b = rings[ix][ir], rings[ix + 1][ir]
            c, d = rings[ix + 1][ir + 1], rings[ix][ir + 1]
            mb.add_quad(a, b, c, d)

    def add_fin(pts_3d: List[Tuple[float, float, float]]) -> None:
        ids = [mb.add_vertex(p, (0.3, 0.7), (0.0, 1.0, 0.0)) for p in pts_3d]
        ids_b = [mb.add_vertex(p, (0.3, 0.7), (0.0, -1.0, 0.0)) for p in pts_3d]
        for k in range(1, len(ids) - 1):
            mb.add_tri(ids[0], ids[k], ids[k + 1])
            mb.add_tri(ids_b[0], ids_b[k + 1], ids_b[k])

    # Forked caudal tail fin
    x0 = -0.48 * length
    x1 = -0.78 * length
    x_fork = -0.60 * length if style != "grouper" else -0.76 * length
    th_h = max_h * 1.15
    add_fin([(x0, 0, -0.25 * max_h), (x1, 0, -th_h), (x_fork, 0, 0.0), (x1, 0, th_h), (x0, 0, 0.25 * max_h)])
    # Dorsal fin
    add_fin([(0.18 * length, 0, -0.78 * max_h), (-0.06 * length, 0, -1.55 * max_h), (-0.28 * length, 0, -0.65 * max_h)])
    # Ventral/anal fin
    add_fin([(-0.08 * length, 0, 0.72 * max_h), (-0.26 * length, 0, 1.25 * max_h), (-0.34 * length, 0, 0.50 * max_h)])
    # Pectoral side fins
    for sgn in (-1.0, 1.0):
        add_fin([
            (0.16 * length, sgn * max_w * 0.7, 0.22 * max_h),
            (-0.06 * length, sgn * max_w * 2.8, 0.45 * max_h),
            (-0.02 * length, sgn * max_w * 0.7, 0.40 * max_h),
        ])
    return mb


def build_manta_ray_mesh() -> MeshBuilder:
    """Graceful 2.6 m wingspan manta ray mesh (head along +X, dorsal -Z)."""
    mb = MeshBuilder()
    # Central flattened body
    mb.add_sphere((0.0, 0.0, 0.0), 0.75, 0.45, 0.12, n_lon=16, n_lat=10)
    # Swept diamond pectoral wings (thickened top + bottom)
    for sgn in (-1.0, 1.0):
        p_lead = (0.45, sgn * 0.30, 0.0)
        p_tip = (-0.15, sgn * 1.35, -0.06)
        p_trail = (-0.55, sgn * 0.22, 0.02)
        p_mid_top = (0.0, sgn * 0.55, -0.07)
        p_mid_bot = (0.0, sgn * 0.55, 0.07)
        t_ids = [mb.add_vertex(p, (0.5 + 0.3 * p[0], 0.5 + 0.35 * p[1]), (0, 0, -1)) for p in (p_lead, p_tip, p_trail, p_mid_top)]
        b_ids = [mb.add_vertex(p, (0.5 + 0.3 * p[0], 0.5 + 0.35 * p[1]), (0, 0, 1)) for p in (p_lead, p_tip, p_trail, p_mid_bot)]
        if sgn > 0:
            mb.add_tri(t_ids[0], t_ids[3], t_ids[1])
            mb.add_tri(t_ids[1], t_ids[3], t_ids[2])
            mb.add_tri(t_ids[2], t_ids[3], t_ids[0])
            mb.add_tri(b_ids[0], b_ids[1], b_ids[3])
            mb.add_tri(b_ids[1], b_ids[2], b_ids[3])
            mb.add_tri(b_ids[2], b_ids[0], b_ids[3])
        else:
            mb.add_tri(t_ids[0], t_ids[1], t_ids[3])
            mb.add_tri(t_ids[1], t_ids[2], t_ids[3])
            mb.add_tri(t_ids[2], t_ids[0], t_ids[3])
            mb.add_tri(b_ids[0], b_ids[3], b_ids[1])
            mb.add_tri(b_ids[1], b_ids[3], b_ids[2])
            mb.add_tri(b_ids[2], b_ids[3], b_ids[0])
        # Cephalic lobes in front
        mb.add_box((0.72, sgn * 0.18, 0.03), (0.30, 0.07, 0.06))
    # Long whip tail
    mb.add_cylinder_x(-1.75, -0.55, 0.012, 0.055, n_rad=10, n_ax=4)
    return mb


def build_reef_shark_mesh() -> MeshBuilder:
    """Patrolling 2.2 m reef shark mesh (head +X, dorsal -Z)."""
    mb = build_fish_mesh("grouper")
    # Scale up & elongate via fresh build for proper shark silhouette
    mb = MeshBuilder()
    length, max_w, max_h = 2.15, 0.21, 0.24
    n_x, n_r = 18, 14
    rings = []
    for ix in range(n_x + 1):
        t = ix / n_x
        x = (t - 0.5) * length
        prof = math.sin(math.pi * (t ** 0.65))
        if t < 0.22:
            prof = max(prof * 0.9, 0.14)
        ring = []
        for ir in range(n_r + 1):
            ang = 2.0 * math.pi * (ir / n_r)
            ring.append(mb.add_vertex((x, max_w * prof * math.cos(ang), -max_h * prof * math.sin(ang)), (t, ir / n_r), (0, math.cos(ang), -math.sin(ang))))
        rings.append(ring)
    for ix in range(n_x):
        for ir in range(n_r):
            mb.add_quad(rings[ix][ir], rings[ix + 1][ir], rings[ix + 1][ir + 1], rings[ix][ir + 1])

    def fin(pts: List[Tuple[float, float, float]]) -> None:
        a = [mb.add_vertex(p, (0.5, 0.5), (0, 1, 0)) for p in pts]
        b = [mb.add_vertex(p, (0.5, 0.5), (0, -1, 0)) for p in pts]
        for k in range(1, len(a) - 1):
            mb.add_tri(a[0], a[k], a[k + 1])
            mb.add_tri(b[0], b[k + 1], b[k])

    # Iconic tall dorsal fin
    fin([(0.24, 0, -0.18), (-0.12, 0, -0.58), (-0.28, 0, -0.16)])
    # Heterocercal shark tail (tall upper lobe)
    fin([(-0.92, 0, -0.05), (-1.45, 0, -0.44), (-1.12, 0, 0.02), (-1.30, 0, 0.22), (-0.92, 0, 0.05)])
    # Wide swept pectoral fins
    for sgn in (-1.0, 1.0):
        fin([(0.32, sgn * 0.14, 0.08), (-0.15, sgn * 0.68, 0.16), (-0.08, sgn * 0.14, 0.10)])
    return mb


def build_bubble_plume_mesh() -> MeshBuilder:
    """Cluster of rising gas bubbles."""
    mb = MeshBuilder()
    bubbles = [
        (0.0, 0.0, 0.0, 0.042),
        (0.07, 0.05, -0.11, 0.032),
        (-0.06, 0.04, -0.22, 0.038),
        (0.03, -0.07, -0.34, 0.026),
        (-0.04, -0.04, -0.46, 0.035),
        (0.05, 0.02, -0.58, 0.024),
        (-0.02, 0.06, -0.70, 0.030),
    ]
    for bx, by, bz, r in bubbles:
        mb.add_sphere((bx, by, bz), r, r, r, 10, 6)
    return mb


def build_debris_meshes() -> Tuple[MeshBuilder, MeshBuilder]:
    """Oil drum and sunken ROV tool basket."""
    drum = MeshBuilder()
    drum.add_cylinder_x(-0.44, 0.44, 0.29, 0.29, n_rad=24, n_ax=3)
    drum.add_cylinder_x(-0.18, -0.13, 0.308, 0.308, n_rad=24, n_ax=1)
    drum.add_cylinder_x(0.13, 0.18, 0.308, 0.308, n_rad=24, n_ax=1)

    basket = MeshBuilder()
    basket.add_box((0.0, 0.0, -0.04), (1.1, 0.75, 0.08))
    for sx in (-0.52, 0.52):
        for sy in (-0.34, 0.34):
            basket.add_box((sx, sy, -0.30), (0.06, 0.06, 0.52))
    for sy in (-0.34, 0.34):
        basket.add_box((0.0, sy, -0.54), (1.10, 0.05, 0.05))
    for sx in (-0.52, 0.52):
        basket.add_box((sx, 0.0, -0.54), (0.05, 0.74, 0.05))
    return drum, basket


def generate_all_meshes(route: PipelineRoute) -> Dict[str, str]:
    """Generate and save all OBJ meshes; return map of unique segment length -> filename."""
    print("[ASSETS] Generating 3D OBJ meshes...")
    pipe_dir = DATA_DIR / "pipeline" / "mesh"
    sb_dir = DATA_DIR / "seabed_extra" / "mesh"
    fish_dir = DATA_DIR / "fish" / "mesh"

    seg_files: Dict[str, str] = {}
    for seg in route.segments:
        key = f"{seg['length']:.1f}"
        if key not in seg_files:
            fname = f"pipe/pipe_seg_{key.replace('.', 'p')}m.obj"
            out = pipe_dir / f"pipe_seg_{key.replace('.', 'p')}m.obj"
            build_pipe_segment_mesh(seg["length"]).write_obj(out)
            seg_files[key] = f"pipeline/mesh/pipe_seg_{key.replace('.', 'p')}m.obj"

    build_flange_mesh().write_obj(pipe_dir / "flange.obj")
    build_anode_mesh().write_obj(pipe_dir / "anode.obj")

    # 3 defect patch size tiers (small ~16cm, medium ~32cm, large ~55cm)
    build_defect_patch_mesh(0.18, math.radians(52)).write_obj(pipe_dir / "defect_small.obj")
    build_defect_patch_mesh(0.36, math.radians(74)).write_obj(pipe_dir / "defect_medium.obj")
    build_defect_patch_mesh(0.58, math.radians(96)).write_obj(pipe_dir / "defect_large.obj")

    # Subsea industrial structures & benthic clutter
    build_plet_manifold_mesh().write_obj(sb_dir / "plet_manifold.obj")
    build_valve_skid_mesh().write_obj(sb_dir / "valve_skid.obj")
    build_end_manifold_mesh().write_obj(sb_dir / "end_manifold.obj")
    build_mattress_mesh().write_obj(sb_dir / "mattress.obj")
    build_crossing_bridge_mesh().write_obj(sb_dir / "crossing_bridge.obj")
    build_mud_mound_mesh().write_obj(sb_dir / "mud_mound.obj")
    build_kelp_cluster_mesh().write_obj(sb_dir / "kelp_cluster.obj")
    drum, basket = build_debris_meshes()
    drum.write_obj(sb_dir / "oil_drum.obj")
    basket.write_obj(sb_dir / "tool_basket.obj")
    for k in range(3):
        build_boulder_mesh(100 + k * 37).write_obj(sb_dir / f"boulder_{k}.obj")

    # Marine life & bubbles + tiny proxy
    build_fish_mesh("silver").write_obj(fish_dir / "fish_silver.obj")
    build_fish_mesh("striped").write_obj(fish_dir / "fish_striped.obj")
    build_fish_mesh("grouper").write_obj(fish_dir / "fish_grouper.obj")
    build_manta_ray_mesh().write_obj(fish_dir / "manta_ray.obj")
    build_reef_shark_mesh().write_obj(fish_dir / "reef_shark.obj")
    build_bubble_plume_mesh().write_obj(fish_dir / "bubble_plume.obj")

    proxy = MeshBuilder()
    proxy.add_box((0, 0, 0), (0.10, 0.05, 0.05))
    proxy.write_obj(fish_dir / "proxy_box.obj")

    return seg_files


# ---------------------------------------------------------------------------
# 5. Defect Placement & Ground-Truth Export
# ---------------------------------------------------------------------------
def build_defects(route: PipelineRoute, rng: np.random.Generator) -> List[Dict]:
    """Place 16 defects (5 crack, 6 corrosion, 5 wear) across the 82 m pipeline with exact NED GT."""
    # Carefully distributed along the entire pipeline (avoiding flange joints & deep buried center)
    # (s_m, type, size_tier, theta_deg [0=top, -45=port, +45=starboard], has_bubble_leak)
    plan = [
        (4.5,  "corrosion", "medium",   0.0, False),
        (9.2,  "crack",     "small",  -22.0, False),
        (13.8, "wear",      "medium",  28.0, False),
        (18.5, "corrosion", "large",  -32.0, False),
        (24.8, "crack",     "large",    8.0, True),   # ACTIVE GAS LEAK CRACK!
        (27.6, "wear",      "small",  -18.0, False),
        (33.2, "corrosion", "medium",  10.0, False),  # exposed crown of partially buried pipe!
        (39.4, "crack",     "medium",  34.0, False),
        (44.0, "wear",      "large",    0.0, False),
        (48.6, "corrosion", "small",  -28.0, False),
        (53.4, "crack",     "medium", -12.0, False),
        (57.8, "corrosion", "large",   24.0, False),  # right on the free-span section!
        (62.5, "wear",      "medium", -36.0, False),
        (67.2, "crack",     "small",   18.0, False),
        (71.8, "corrosion", "medium",   0.0, False),
        (76.4, "wear",      "large",  -15.0, False),
    ]
    tier_info = {
        "small":  ("pipeline/mesh/defect_small.obj",  0.18, 52.0),
        "medium": ("pipeline/mesh/defect_medium.obj", 0.36, 74.0),
        "large":  ("pipeline/mesh/defect_large.obj",  0.58, 96.0),
    }
    defects: List[Dict] = []
    for idx, (s_base, dtype, tier, th_base, leak) in enumerate(plan, start=1):
        # Seeded jitter so changing --seed creates genuine variants while staying valid
        s_val = s_base + float(rng.uniform(-0.35, 0.35))
        th_deg = th_base + float(rng.uniform(-6.0, 6.0))
        pos, yaw, slope, seg = route.sample(s_val)
        mesh_file, size_m, arc_deg = tier_info[tier]

        # Rotate patch around pipe local +X by roll = theta_rad
        # In pipe local frame: top is (0, 0, -r), starboard is (0, +r, 0).
        # Rotating around +X by +th rotates (0,0,-r) -> (0, r*sin(th), -r*cos(th)).
        th_rad = math.radians(th_deg)
        r_surf = 0.256
        # Transform local surface point (0, r*sin(th), -r*cos(th)) to world NED
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(-slope), math.sin(-slope)
        # R_z(yaw) * R_y(-slope) * [0, y_l, z_l]
        yl = r_surf * math.sin(th_rad)
        zl = -r_surf * math.cos(th_rad)
        wx = pos[0] + cy * sp * zl - sy * yl
        wy = pos[1] + sy * sp * zl + cy * yl
        wz = pos[2] + cp * zl

        defects.append(
            {
                "id": f"D{idx:02d}",
                "type": dtype,
                "size_tier": tier,
                "size_m": size_m,
                "arc_deg": arc_deg,
                "s_m": round(s_val, 3),
                "theta_deg": round(th_deg, 1),
                "pipe_center_ned": [round(float(pos[0]), 3), round(float(pos[1]), 3), round(float(pos[2]), 3)],
                "surface_ned": [round(float(wx), 3), round(float(wy), 3), round(float(wz), 3)],
                "sf_rpy": [round(th_rad, 5), round(-slope, 5), round(yaw, 5)],
                "mesh": mesh_file,
                "look": f"pipe_{dtype}",
                "has_bubble_leak": leak,
                "segment_tag": seg["tag"],
            }
        )
    return defects


# ---------------------------------------------------------------------------
# 6. XML Scenario Writers
# ---------------------------------------------------------------------------
def write_inspection_looks() -> None:
    xml = """<?xml version="1.0"?>
<scenario>
    <materials>
        <material name="Steel" density="7850.0" restitution="0.85"/>
        <material name="Concrete" density="2400.0" restitution="0.55"/>
        <material name="Rock" density="2650.0" restitution="0.65"/>
        <material name="Silt" density="1450.0" restitution="0.15"/>
        <material name="BuoyFoam" density="180.0" restitution="0.4"/>
        <material name="Kevlar" density="1350.0" restitution="0.3"/>
        <friction_table>
            <friction material1="Neutral" material2="Steel" static="0.5" dynamic="0.25"/>
            <friction material1="Neutral" material2="Concrete" static="0.6" dynamic="0.35"/>
            <friction material1="Neutral" material2="Rock" static="0.7" dynamic="0.4"/>
            <friction material1="Neutral" material2="Silt" static="0.4" dynamic="0.2"/>
            <friction material1="Steel" material2="Steel" static="0.45" dynamic="0.2"/>
            <friction material1="Steel" material2="Concrete" static="0.6" dynamic="0.3"/>
            <friction material1="Polyethylene" material2="Steel" static="0.4" dynamic="0.2"/>
            <friction material1="Polyethylene" material2="Rock" static="0.5" dynamic="0.3"/>
            <friction material1="Polyethylene" material2="Silt" static="0.3" dynamic="0.15"/>
            <friction material1="Polycarbonate" material2="Steel" static="0.4" dynamic="0.2"/>
            <friction material1="Polycarbonate" material2="Rock" static="0.5" dynamic="0.3"/>
            <friction material1="BuoyFoam" material2="Neutral" static="0.4" dynamic="0.2"/>
            <friction material1="Kevlar" material2="Neutral" static="0.5" dynamic="0.25"/>
        </friction_table>
    </materials>

    <looks>
        <!-- Bathymetry & benthic geology -->
        <look name="seabed_deep" gray="1.0" roughness="0.92" metalness="0.0"
              texture="seabed_extra/texture/seabed_albedo.png"
              normal_map="seabed_extra/texture/seabed_normal.png"/>
        <look name="mud_dark" gray="1.0" roughness="0.96" metalness="0.0"
              texture="seabed_extra/texture/mud_albedo.png"
              normal_map="seabed_extra/texture/mud_normal.png"/>
        <look name="rock_basalt" gray="1.0" roughness="0.88" metalness="0.05"
              texture="seabed_extra/texture/rock_albedo.png"
              normal_map="seabed_extra/texture/rock_normal.png"/>
        <look name="concrete_mattress" gray="1.0" roughness="0.90" metalness="0.0"
              texture="seabed_extra/texture/concrete_albedo.png"
              normal_map="seabed_extra/texture/concrete_normal.png"/>
        <look name="industrial_yellow" gray="1.0" roughness="0.42" metalness="0.35"
              texture="seabed_extra/texture/industrial_yellow_albedo.png"
              normal_map="seabed_extra/texture/industrial_yellow_normal.png"/>
        <look name="kelp_fronds" gray="1.0" roughness="0.78" metalness="0.0"
              texture="seabed_extra/texture/kelp_albedo.png"
              normal_map="seabed_extra/texture/kelp_normal.png"/>
        <look name="buoy_orange" rgb="0.95 0.42 0.06" roughness="0.35" metalness="0.05"/>
        <look name="tether_yellow" rgb="0.88 0.78 0.12" roughness="0.55" metalness="0.0"/>

        <!-- Pipeline & defects -->
        <look name="pipe_clean" gray="1.0" roughness="0.52" metalness="0.22"
              texture="pipeline/texture/pipe_clean_albedo.png"
              normal_map="pipeline/texture/pipe_clean_normal.png"/>
        <look name="pipe_flange" gray="1.0" roughness="0.42" metalness="0.82"
              texture="pipeline/texture/pipe_flange_albedo.png"
              normal_map="pipeline/texture/pipe_flange_normal.png"/>
        <look name="pipe_anode" gray="1.0" roughness="0.30" metalness="0.92"
              texture="pipeline/texture/pipe_anode_albedo.png"
              normal_map="pipeline/texture/pipe_anode_normal.png"/>
        <look name="pipe_corrosion" gray="1.0" roughness="0.88" metalness="0.14"
              texture="pipeline/texture/pipe_corrosion_albedo.png"
              normal_map="pipeline/texture/pipe_corrosion_normal.png"/>
        <look name="pipe_crack" gray="1.0" roughness="0.60" metalness="0.22"
              texture="pipeline/texture/pipe_crack_albedo.png"
              normal_map="pipeline/texture/pipe_crack_normal.png"/>
        <look name="pipe_wear" gray="1.0" roughness="0.28" metalness="0.18"
              texture="pipeline/texture/pipe_wear_albedo.png"
              normal_map="pipeline/texture/pipe_wear_normal.png"/>

        <!-- Marine life & gas leak bubbles -->
        <look name="fish_silver" gray="1.0" roughness="0.24" metalness="0.45"
              texture="fish/texture/fish_silver_albedo.png"
              normal_map="fish/texture/fish_normal.png"/>
        <look name="fish_striped" gray="1.0" roughness="0.36" metalness="0.18"
              texture="fish/texture/fish_striped_albedo.png"
              normal_map="fish/texture/fish_normal.png"/>
        <look name="fish_grouper" gray="1.0" roughness="0.52" metalness="0.08"
              texture="fish/texture/fish_grouper_albedo.png"
              normal_map="fish/texture/fish_normal.png"/>
        <look name="manta_skin" gray="1.0" roughness="0.38" metalness="0.12"
              texture="fish/texture/manta_albedo.png"
              normal_map="fish/texture/fish_normal.png"/>
        <look name="shark_skin" gray="1.0" roughness="0.32" metalness="0.22"
              texture="fish/texture/shark_albedo.png"
              normal_map="fish/texture/fish_normal.png"/>
        <look name="gas_bubble" rgb="0.82 0.96 1.0" roughness="0.05" metalness="0.15"/>
    </looks>
</scenario>
"""
    (SCENARIOS_DIR / "inspection_looks.scn").write_text(xml, encoding="utf-8")


def write_inspection_pipeline(route: PipelineRoute, seg_files: Dict[str, str], defects: List[Dict]) -> None:
    lines = ['<?xml version="1.0"?>\n<scenario>\n']
    lines.append("    <!-- 82 m multi-segment subsea pipeline with bends, flanges, anodes, and 16 ground-truth defects -->\n")

    for seg in route.segments:
        key = f"{seg['length']:.1f}"
        mesh = seg_files[key]
        px, py, pz = seg["p_mid"]
        r, p, y = seg["sf_rpy"]
        lines.append(
            f"""    <static name="PipeSeg_{seg['index']:02d}" type="model">
        <physical>
            <mesh filename="{mesh}" scale="1.0" convex="true"/>
            <origin xyz="0.0 0.0 0.0" rpy="0.0 0.0 0.0"/>
        </physical>
        <visual>
            <mesh filename="{mesh}" scale="1.0"/>
            <origin xyz="0.0 0.0 0.0" rpy="0.0 0.0 0.0"/>
        </visual>
        <material name="Steel"/>
        <look name="pipe_clean"/>
        <world_transform xyz="{px:.4f} {py:.4f} {pz:.4f}" rpy="{r:.5f} {p:.5f} {y:.5f}"/>
    </static>\n"""
        )

    # Bolted flanges at every joint (including smooth bend connectors)
    for jidx, jt in enumerate(route.joints):
        px, py, pz = jt["pos"]
        yaw = jt["yaw_rad"]
        slope = jt["slope_rad"]
        lines.append(
            f"""    <static name="PipeFlange_{jidx:02d}" type="model">
        <physical>
            <mesh filename="pipeline/mesh/flange.obj" scale="1.0" convex="true"/>
            <origin xyz="0.0 0.0 0.0" rpy="0.0 0.0 0.0"/>
        </physical>
        <visual>
            <mesh filename="pipeline/mesh/flange.obj" scale="1.0"/>
            <origin xyz="0.0 0.0 0.0" rpy="0.0 0.0 0.0"/>
        </visual>
        <material name="Steel"/>
        <look name="pipe_flange"/>
        <world_transform xyz="{px:.4f} {py:.4f} {pz:.4f}" rpy="0.0 {-slope:.5f} {yaw:.5f}"/>
    </static>\n"""
        )

    # Sacrificial zinc bracelet anodes every ~12 m
    for aidx, s_an in enumerate((6.0, 17.0, 29.0, 42.5, 55.0, 66.5, 77.5)):
        pos, yaw, slope, _ = route.sample(s_an)
        lines.append(
            f"""    <static name="PipeAnode_{aidx:02d}" type="model">
        <physical>
            <mesh filename="pipeline/mesh/anode.obj" scale="1.0" convex="true"/>
            <origin xyz="0.0 0.0 0.0" rpy="0.0 0.0 0.0"/>
        </physical>
        <visual>
            <mesh filename="pipeline/mesh/anode.obj" scale="1.0"/>
            <origin xyz="0.0 0.0 0.0" rpy="0.0 0.0 0.0"/>
        </visual>
        <material name="Steel"/>
        <look name="pipe_anode"/>
        <world_transform xyz="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" rpy="0.0 {-slope:.5f} {yaw:.5f}"/>
    </static>\n"""
        )

    # 16 Ground-Truth Defect Patches
    for d in defects:
        px, py, pz = d["pipe_center_ned"]
        r, p, y = d["sf_rpy"]
        lines.append(
            f"""    <static name="Defect_{d['id']}_{d['type']}" type="model">
        <physical>
            <mesh filename="{d['mesh']}" scale="1.0" convex="true"/>
            <origin xyz="0.0 0.0 0.0" rpy="0.0 0.0 0.0"/>
        </physical>
        <visual>
            <mesh filename="{d['mesh']}" scale="1.0"/>
            <origin xyz="0.0 0.0 0.0" rpy="0.0 0.0 0.0"/>
        </visual>
        <material name="Steel"/>
        <look name="{d['look']}"/>
        <world_transform xyz="{px:.4f} {py:.4f} {pz:.4f}" rpy="{r:.5f} {p:.5f} {y:.5f}"/>
    </static>\n"""
        )

    lines.append("</scenario>\n")
    (SCENARIOS_DIR / "inspection_pipeline.scn").write_text("".join(lines), encoding="utf-8")


def write_inspection_seabed(route: PipelineRoute, bathy: Dict, rng: np.random.Generator) -> Dict:
    """Write complex deep-sea terrain, subsea structures, beacons, boulders, mattresses, kelp, corals, tethered buoys."""
    sample_z = bathy["sample_z"]
    lines = ['<?xml version="1.0"?>\n<scenario>\n']

    # Coral looks (keep self-contained so we don't depend on corals_pipeline.scn positions)
    lines.append("""    <looks>
        <look name="InspCoral1" gray="1.0" roughness="0.95" metalness="0.0" texture="corals/texture/corals0.png" normal_map="corals/texture/corals_normal.png"/>
        <look name="InspCoral2" gray="1.0" roughness="0.95" metalness="0.0" texture="corals/texture/corals1.png" normal_map="corals/texture/corals_normal.png"/>
        <look name="InspCoralTree" gray="1.0" roughness="0.95" metalness="0.0" texture="corals/texture/coralsTree.png" normal_map="corals/texture/coralsTree_normal.png"/>
    </looks>\n""")

    # 1. 16-bit Heightmap Seabed Terrain
    lines.append(
        f"""    <static name="DeepSeabedTerrain" type="terrain">
        <height_map filename="seabed_extra/texture/seabed_height16.png"/>
        <dimensions scalex="{bathy['scale']:.6f}" scaley="{bathy['scale']:.6f}" height="{bathy['height_span']:.4f}"/>
        <material name="Silt"/>
        <look name="seabed_deep" uv_scale="16.0"/>
        <world_transform xyz="{bathy['cx']:.4f} {bathy['cy']:.4f} {bathy['origin_z']:.4f}" rpy="0.0 0.0 0.0"/>
    </static>\n"""
    )

    # 2. Subsea Industrial Structures + Glowing Status Beacons
    structures_meta: Dict[str, List[float]] = {}
    # Start PLET at s = 0
    p0, y0, _, _ = route.sample(0.0)
    z_plet = sample_z(float(p0[0] - 1.2), float(p0[1]))
    structures_meta["PLET_Start"] = [round(float(p0[0] - 1.2), 2), round(float(p0[1]), 2), round(z_plet, 2)]
    lines.append(
        f"""    <static name="Subsea_PLET_Start" type="model">
        <physical><mesh filename="seabed_extra/mesh/plet_manifold.obj" scale="1.0" convex="false"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="seabed_extra/mesh/plet_manifold.obj" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Steel"/><look name="industrial_yellow"/>
        <world_transform xyz="{p0[0] - 1.2:.4f} {p0[1]:.4f} {z_plet:.4f}" rpy="0.0 0.0 {y0:.5f}"/>
    </static>
    <light name="Beacon_PLET_Green">
        <specs radius="0.07" illuminance="180.0"/>
        <color rgb="0.15 1.0 0.35"/>
        <world_transform xyz="{p0[0] - 1.2:.4f} {p0[1] + 0.95:.4f} {z_plet - 1.92:.4f}" rpy="0.0 0.0 0.0"/>
    </light>\n"""
    )

    # Midline Valve Skid at s = 41.0 m
    pm, ym, _, _ = route.sample(41.0)
    z_vm = sample_z(float(pm[0]), float(pm[1]))
    structures_meta["ValveSkid_Mid"] = [round(float(pm[0]), 2), round(float(pm[1]), 2), round(z_vm, 2)]
    lines.append(
        f"""    <static name="Subsea_ValveSkid_Mid" type="model">
        <physical><mesh filename="seabed_extra/mesh/valve_skid.obj" scale="1.0" convex="false"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="seabed_extra/mesh/valve_skid.obj" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Steel"/><look name="industrial_yellow"/>
        <world_transform xyz="{pm[0]:.4f} {pm[1]:.4f} {z_vm:.4f}" rpy="0.0 0.0 {ym:.5f}"/>
    </static>
    <light name="Beacon_ValveSkid_Amber">
        <specs radius="0.07" illuminance="180.0"/>
        <color rgb="1.0 0.65 0.08"/>
        <world_transform xyz="{pm[0]:.4f} {pm[1] + 1.15:.4f} {z_vm - 1.58:.4f}" rpy="0.0 0.0 0.0"/>
    </light>\n"""
    )

    # Crossing Jumper Bridge at s = 55.2 m (near free-span)
    pc, yc, _, _ = route.sample(55.2)
    z_cb = sample_z(float(pc[0]), float(pc[1]))
    lines.append(
        f"""    <static name="Subsea_Crossing_Bridge" type="model">
        <physical><mesh filename="seabed_extra/mesh/crossing_bridge.obj" scale="1.0" convex="false"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="seabed_extra/mesh/crossing_bridge.obj" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Concrete"/><look name="concrete_mattress"/>
        <world_transform xyz="{pc[0]:.4f} {pc[1]:.4f} {min(z_cb, float(pc[2]) + 0.30):.4f}" rpy="0.0 0.0 {yc:.5f}"/>
    </static>\n"""
    )

    # End Manifold / Xmas Tree at terminus
    pe, ye, _, _ = route.sample(route.total_length - 0.1)
    ex = float(pe[0] + 1.4 * math.cos(ye))
    ey = float(pe[1] + 1.4 * math.sin(ye))
    z_em = sample_z(ex, ey)
    structures_meta["Manifold_End"] = [round(ex, 2), round(ey, 2), round(z_em, 2)]
    lines.append(
        f"""    <static name="Subsea_Manifold_End" type="model">
        <physical><mesh filename="seabed_extra/mesh/end_manifold.obj" scale="1.0" convex="false"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="seabed_extra/mesh/end_manifold.obj" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Steel"/><look name="industrial_yellow"/>
        <world_transform xyz="{ex:.4f} {ey:.4f} {z_em:.4f}" rpy="0.0 0.0 {ye:.5f}"/>
    </static>
    <light name="Beacon_End_Red">
        <specs radius="0.08" illuminance="210.0"/>
        <color rgb="1.0 0.18 0.12"/>
        <world_transform xyz="{ex + 0.7 * math.cos(ye):.4f} {ey + 0.7 * math.sin(ye):.4f} {z_em - 3.05:.4f}" rpy="0.0 0.0 0.0"/>
    </light>\n"""
    )

    # 3. 10 Concrete Stability Mattresses draped over the pipeline (skip buried & free-span zones!)
    mattress_s = [7.2, 14.8, 21.8, 28.4, 38.2, 46.8, 51.4, 63.8, 69.8, 75.0]
    for midx, ms in enumerate(mattress_s):
        p, y, sl, _ = route.sample(ms)
        lines.append(
            f"""    <static name="ConcreteMattress_{midx:02d}" type="model">
        <physical><mesh filename="seabed_extra/mesh/mattress.obj" scale="1.0" convex="true"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="seabed_extra/mesh/mattress.obj" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Concrete"/><look name="concrete_mattress"/>
        <world_transform xyz="{p[0]:.4f} {p[1]:.4f} {p[2] + 0.28:.4f}" rpy="0.0 {-sl:.5f} {y:.5f}"/>
    </static>\n"""
        )

    # 4. 16 Dark Mud / Silt Mounds (including 2 flanking the buried section!)
    buried_s_list = [31.5, 35.2]
    for idx, bs in enumerate(buried_s_list):
        p, y, _, _ = route.sample(bs)
        side = 1.15 if idx == 0 else -1.15
        mx = float(p[0] - side * math.sin(y))
        my = float(p[1] + side * math.cos(y))
        mz = sample_z(mx, my) + 0.06
        lines.append(
            f"""    <static name="BurialSiltMound_{idx:02d}" type="model">
        <physical><mesh filename="seabed_extra/mesh/mud_mound.obj" scale="0.72" convex="true"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="seabed_extra/mesh/mud_mound.obj" scale="0.72"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Silt"/><look name="mud_dark"/>
        <world_transform xyz="{mx:.4f} {my:.4f} {mz:.4f}" rpy="0.0 0.0 {y:.4f}"/>
    </static>\n"""
        )

    for idx in range(14):
        s_m = float(rng.uniform(2.0, route.total_length - 2.0))
        p, y, _, _ = route.sample(s_m)
        side = (1.0 if idx % 2 == 0 else -1.0) * float(rng.uniform(2.2, 7.5))
        mx = float(p[0] - side * math.sin(y))
        my = float(p[1] + side * math.cos(y))
        mz = sample_z(mx, my) + 0.05
        sc = float(rng.uniform(0.8, 1.8))
        lines.append(
            f"""    <static name="MudMound_{idx:02d}" type="model">
        <physical><mesh filename="seabed_extra/mesh/mud_mound.obj" scale="{sc:.2f}" convex="true"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="seabed_extra/mesh/mud_mound.obj" scale="{sc:.2f}"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Silt"/><look name="mud_dark"/>
        <world_transform xyz="{mx:.4f} {my:.4f} {mz:.4f}" rpy="0.0 0.0 {rng.uniform(0, 6.28):.4f}"/>
    </static>\n"""
        )

    # 5. 46 Volcanic Basalt Boulders & Rock Outcrops framing the corridor canyon (always > 2.3 m from pipe!)
    for bidx in range(46):
        s_b = float(rng.uniform(-4.0, route.total_length + 6.0))
        p, y, _, _ = route.sample(max(0.0, min(route.total_length, s_b)))
        side = (1.0 if bidx % 2 == 0 else -1.0) * float(rng.uniform(2.6, 13.5))
        bx = float(p[0] - side * math.sin(y))
        by = float(p[1] + side * math.cos(y))
        d_pipe, _, _ = route.distance_and_nearest(bx, by)
        if d_pipe < 2.3:
            continue
        bz = sample_z(bx, by) + 0.12
        sc = float(rng.uniform(0.45, 2.35))
        mesh = f"seabed_extra/mesh/boulder_{bidx % 3}.obj"
        lines.append(
            f"""    <static name="BasaltBoulder_{bidx:02d}" type="model">
        <physical><mesh filename="{mesh}" scale="{sc:.2f}" convex="true"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="{mesh}" scale="{sc:.2f}"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Rock"/><look name="rock_basalt"/>
        <world_transform xyz="{bx:.4f} {by:.4f} {bz:.4f}" rpy="{rng.uniform(-0.2, 0.2):.3f} {rng.uniform(-0.2, 0.2):.3f} {rng.uniform(0, 6.28):.3f}"/>
    </static>\n"""
        )

    # 6. 22 Kelp Clusters & 24 Relocated Deep Corals along rocky banks (clear of flight corridor > 2.2 m)
    for kidx in range(22):
        s_k = float(rng.uniform(1.0, route.total_length - 1.0))
        p, y, _, _ = route.sample(s_k)
        side = (1.0 if kidx % 2 == 0 else -1.0) * float(rng.uniform(2.5, 9.0))
        kx = float(p[0] - side * math.sin(y))
        ky = float(p[1] + side * math.cos(y))
        if route.distance_and_nearest(kx, ky)[0] < 2.2:
            continue
        kz = sample_z(kx, ky) + 0.05
        sc = float(rng.uniform(0.75, 1.45))
        lines.append(
            f"""    <static name="KelpCluster_{kidx:02d}" type="model">
        <physical><mesh filename="fish/mesh/proxy_box.obj" scale="0.5" convex="true"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="seabed_extra/mesh/kelp_cluster.obj" scale="{sc:.2f}"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Neutral"/><look name="kelp_fronds"/>
        <world_transform xyz="{kx:.4f} {ky:.4f} {kz:.4f}" rpy="0.0 0.0 {rng.uniform(0, 6.28):.3f}"/>
    </static>\n"""
        )

    coral_assets = [
        ("corals/mesh/brain.obj", "InspCoral1", 1.8),
        ("corals/mesh/tubolar.obj", "InspCoral1", 2.0),
        ("corals/mesh/tubolar_big.obj", "InspCoral2", 1.6),
        ("corals/mesh/sponge.obj", "InspCoral1", 1.8),
        ("corals/mesh/tree.obj", "InspCoralTree", 2.0),
    ]
    for cidx in range(24):
        s_c = float(rng.uniform(2.0, route.total_length - 2.0))
        p, y, _, _ = route.sample(s_c)
        side = (1.0 if cidx % 2 == 0 else -1.0) * float(rng.uniform(2.6, 8.5))
        cx_ = float(p[0] - side * math.sin(y))
        cy_ = float(p[1] + side * math.cos(y))
        if route.distance_and_nearest(cx_, cy_)[0] < 2.3:
            continue
        cz_ = sample_z(cx_, cy_) + 0.06
        cmesh, clook, cscale = coral_assets[cidx % len(coral_assets)]
        sc = cscale * float(rng.uniform(0.75, 1.25))
        lines.append(
            f"""    <static name="DeepCoral_{cidx:02d}" type="model">
        <physical><mesh filename="{cmesh}" scale="{sc:.2f}" convex="true"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="{cmesh}" scale="{sc:.2f}"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Rock"/><look name="{clook}"/>
        <world_transform xyz="{cx_:.4f} {cy_:.4f} {cz_:.4f}" rpy="0.0 0.0 {rng.uniform(0, 6.28):.3f}"/>
    </static>\n"""
        )

    # 7. Sunken Industrial Debris (Tool Basket + Rusty Oil Drums off-axis)
    debris_specs = [
        ("SunkenToolBasket", "seabed_extra/mesh/tool_basket.obj", "industrial_yellow", 16.5, 2.8, 0.4),
        ("SunkenDrum_01", "seabed_extra/mesh/oil_drum.obj", "pipe_corrosion", 29.0, -3.1, 1.1),
        ("SunkenDrum_02", "seabed_extra/mesh/oil_drum.obj", "pipe_corrosion", 61.0, 3.2, -0.7),
    ]
    for name, mesh, look, ds, side, ryaw in debris_specs:
        p, y, _, _ = route.sample(ds)
        dx = float(p[0] - side * math.sin(y))
        dy = float(p[1] + side * math.cos(y))
        dz = sample_z(dx, dy) - 0.05
        lines.append(
            f"""    <static name="{name}" type="model">
        <physical><mesh filename="{mesh}" scale="1.0" convex="true"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="{mesh}" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Steel"/><look name="{look}"/>
        <world_transform xyz="{dx:.4f} {dy:.4f} {dz:.4f}" rpy="0.12 -0.08 {y + ryaw:.3f}"/>
    </static>\n"""
        )

    # 8. Two Physics-Simulated Tethered Subsea Marker Buoys (<dynamic> + soft-body <cable>)
    buoy_specs = [
        ("MarkerBuoy_Start", 2.5, -3.6),
        ("MarkerBuoy_Mid", 42.0, 3.8),
    ]
    for bname, bs, side in buoy_specs:
        p, y, _, _ = route.sample(bs)
        bx = float(p[0] - side * math.sin(y))
        by = float(p[1] + side * math.cos(y))
        bz_anchor = sample_z(bx, by)
        bz_float = bz_anchor - 2.6
        lines.append(
            f"""    <dynamic name="{bname}" type="sphere" physics="submerged" buoyant="true">
        <dimensions radius="0.24"/>
        <origin xyz="0.0 0.0 0.0" rpy="0.0 0.0 0.0"/>
        <material name="BuoyFoam"/>
        <look name="buoy_orange"/>
        <world_transform xyz="{bx:.4f} {by:.4f} {bz_float:.4f}" rpy="0.0 0.0 0.0"/>
    </dynamic>
    <cable name="{bname}_Tether" physics="submerged" buoyant="false" collisions="false">
        <geometry diameter="0.024" number_of_segments="16"/>
        <material name="Kevlar" stretch_factor="0.02"/>
        <look name="tether_yellow" uv_scale="6.0"/>
        <first_end position="{bx:.4f} {by:.4f} {bz_anchor:.4f}" anchor="world"/>
        <second_end position="{bx:.4f} {by:.4f} {bz_float + 0.24:.4f}" anchor="dynamic">
            <body name="{bname}"/>
        </second_end>
    </cable>\n"""
        )

    lines.append("</scenario>\n")
    (SCENARIOS_DIR / "inspection_seabed.scn").write_text("".join(lines), encoding="utf-8")
    return structures_meta


def write_inspection_fish(route: PipelineRoute, defects: List[Dict], rng: np.random.Generator) -> Dict:
    """Generate 40 schooling fish (5 schools) + manta ray + reef shark + 12 rising gas-leak bubble clusters."""
    lines = ['<?xml version="1.0"?>\n<scenario>\n']
    fish_count = 0

    def add_loop_creature(
        name: str,
        mesh: str,
        look: str,
        scale: float,
        waypoints: List[Tuple[float, float, float]],
        speed: float,
    ) -> None:
        # Compute cumulative arc length -> keypoint times & exact tangent heading
        n = len(waypoints)
        pts = [np.array(w, dtype=np.float64) for w in waypoints]
        times = [0.0]
        for k in range(n):
            d = float(np.linalg.norm(pts[(k + 1) % n] - pts[k]))
            times.append(times[-1] + max(d / max(speed, 0.1), 0.4))

        kp_lines = []
        for k in range(n + 1):
            p_cur = pts[k % n]
            p_prev = pts[(k - 1) % n]
            p_next = pts[(k + 1) % n]
            tang = p_next - p_prev
            yaw = math.atan2(tang[1], tang[0])
            horiz = math.hypot(tang[0], tang[1]) + 1e-6
            # Stonefish ZYX: +X tilts downward (+Z) when pitch < 0
            pitch = -math.atan2(tang[2], horiz)
            pitch = max(-0.35, min(0.35, pitch))
            kp_lines.append(
                f'            <keypoint time="{times[k]:.2f}" xyz="{p_cur[0]:.3f} {p_cur[1]:.3f} {p_cur[2]:.3f}" rpy="0.0 {pitch:.4f} {yaw:.4f}"/>\n'
            )

        lines.append(
            f"""    <animated name="{name}" type="model" collisions="false">
        <physical><mesh filename="fish/mesh/proxy_box.obj" scale="0.5"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="{mesh}" scale="{scale:.3f}"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Neutral"/>
        <look name="{look}"/>
        <trajectory type="catmull-rom" playback="repeat">
{''.join(kp_lines)}        </trajectory>
    </animated>\n"""
        )

    # 5 Fish Schools (40 fish total) distributed across the 82 m pipeline
    schools = [
        # (school_id, s_center, count, mesh, look, rx, ry, z_above, speed, scale_range)
        ("PelagicA",  8.5, 10, "fish/mesh/fish_silver.obj",  "fish_silver",  4.8, 3.0, 1.5, 0.65, (0.85, 1.15)),
        ("ReefB",    22.5,  8, "fish/mesh/fish_striped.obj", "fish_striped", 3.6, 2.6, 1.2, 0.45, (0.90, 1.25)),
        ("PelagicC", 40.5,  9, "fish/mesh/fish_silver.obj",  "fish_silver",  5.5, 3.2, 2.1, 0.72, (0.85, 1.20)),
        ("ReefD",    57.0,  7, "fish/mesh/fish_striped.obj", "fish_striped", 4.0, 2.8, 1.3, 0.48, (0.95, 1.25)),
        ("GrouperE", 71.0,  6, "fish/mesh/fish_grouper.obj", "fish_grouper", 4.5, 3.2, 1.0, 0.36, (0.85, 1.20)),
    ]

    for sid, sc, cnt, mesh, look, rx, ry, z_above, spd, (smin, smax) in schools:
        center, yaw_p, _, _ = route.sample(sc)
        cy, sy = math.cos(yaw_p), math.sin(yaw_p)
        for fi in range(cnt):
            phase = 2.0 * math.pi * (fi / cnt) + float(rng.uniform(-0.25, 0.25))
            dr = float(rng.uniform(0.75, 1.25))
            dz_off = float(rng.uniform(-0.45, 0.65))
            wpts = []
            for k in range(10):
                ang = phase + 2.0 * math.pi * (k / 10.0)
                # Figure-8 / oval school loop
                lx = rx * dr * math.cos(ang)
                ly = ry * dr * math.sin(ang) + (0.6 * math.sin(2 * ang) if "Pelagic" in sid else 0.0)
                wx = float(center[0] + lx * cy - ly * sy)
                wy = float(center[1] + lx * sy + ly * cy)
                wz = float(center[2] - z_above + dz_off + 0.25 * math.sin(2.0 * ang + fi))
                wpts.append((wx, wy, wz))
            add_loop_creature(
                f"Fish_{sid}_{fi:02d}",
                mesh,
                look,
                float(rng.uniform(smin, smax)),
                wpts,
                spd * float(rng.uniform(0.90, 1.12)),
            )
            fish_count += 1

    # Majestic Manta Ray gliding high over the first half of the corridor
    p_manta, _, _, _ = route.sample(28.0)
    manta_wpts = []
    for k in range(12):
        a = 2.0 * math.pi * k / 12.0
        manta_wpts.append(
            (
                float(p_manta[0] + 15.0 * math.cos(a)),
                float(p_manta[1] + 9.0 * math.sin(a)),
                float(p_manta[2] - 4.2 + 0.6 * math.sin(2 * a)),
            )
        )
    add_loop_creature("MantaRay_01", "fish/mesh/manta_ray.obj", "manta_skin", 1.0, manta_wpts, 0.85)

    # Patrolling Reef Shark cruising around the midline & free-span canyon
    p_shark, _, _, _ = route.sample(56.0)
    shark_wpts = []
    for k in range(12):
        a = -2.0 * math.pi * k / 12.0
        shark_wpts.append(
            (
                float(p_shark[0] + 14.0 * math.cos(a)),
                float(p_shark[1] + 8.5 * math.sin(a)),
                float(p_shark[2] - 3.6 + 0.5 * math.cos(2 * a)),
            )
        )
    add_loop_creature("ReefShark_01", "fish/mesh/reef_shark.obj", "shark_skin", 1.0, shark_wpts, 1.05)

    # Animated Rising Gas-Leak Bubble Plumes at the leaking crack + a seabed seep
    leak_def = next((d for d in defects if d["has_bubble_leak"]), defects[0])
    lx, ly, lz = leak_def["surface_ned"]
    bubble_count = 0
    for bi in range(8):
        # Stagger vertical phase by using multiple repeating upward trajectories
        z_bot = lz - 0.05
        z_top = lz - 5.2
        phase = bi / 8.0
        kps = []
        n_steps = 8
        dur = 5.6
        for k in range(n_steps + 1):
            frac = (k / n_steps + phase) % 1.0
            # Keep monotone loop without jump: start each cluster at z_bot with slight horizontal spiral
            f_lin = k / n_steps
            ang = f_lin * 4.5 + bi * 0.9
            r_spr = 0.04 + 0.22 * f_lin
            bx = lx + r_spr * math.cos(ang) + 0.14 * f_lin  # drifts slightly with current!
            by = ly + r_spr * math.sin(ang) + 0.22 * f_lin
            bz = z_bot + (z_top - z_bot) * f_lin
            kps.append(f'            <keypoint time="{f_lin * dur:.2f}" xyz="{bx:.3f} {by:.3f} {bz:.3f}" rpy="0 0 {ang:.3f}"/>\n')
        # Add staggered offset via slightly different period & scale so bubbles flow continuously
        lines.append(
            f"""    <animated name="GasLeakBubbles_{bi:02d}" type="model" collisions="false">
        <physical><mesh filename="fish/mesh/proxy_box.obj" scale="0.2"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="fish/mesh/bubble_plume.obj" scale="{0.75 + 0.08 * (bi % 4):.2f}"/><origin xyz="0 0 {bi * 0.55:.2f}" rpy="0 0 0"/></visual>
        <material name="Neutral"/>
        <look name="gas_bubble"/>
        <trajectory type="pwl" playback="repeat">
{''.join(kps)}        </trajectory>
    </animated>\n"""
        )
        bubble_count += 1

    lines.append("</scenario>\n")
    (SCENARIOS_DIR / "inspection_fish.scn").write_text("".join(lines), encoding="utf-8")
    return {
        "fish_count": fish_count,
        "large_creatures": 2,
        "bubble_clusters": bubble_count,
        "leak_pos": [lx, ly, lz],
    }


def write_mola_inspection_robot(route: PipelineRoute) -> None:
    """Create mola_auv_inspection.scn from original mola_auv_pipeline.scn (untouched!)."""
    orig = (SCENARIOS_DIR / "mola_auv_pipeline.scn").read_text(encoding="utf-8")
    p0, y0, _, _ = route.sample(0.0)
    # Spawn 0.85 m past PLET exit flange, 1.08 m above pipe centerline, facing straight along the pipe!
    spawn_x = float(p0[0] + 0.85)
    spawn_y = float(p0[1])
    spawn_z = float(p0[2] - 1.08)

    out = orig
    # Real subsea ROV light-camera separation: lights mounted outboard & pitched 38 deg downward
    # with 68 deg cone + radius 0.14 (zNear=0.21m) to cover the full lower-center pipe inspection zone!
    out = out.replace(
        '<specs radius="0.01" cone_angle="40.0" illuminance="8500.0"/>',
        '<specs radius="0.14" cone_angle="68.0" illuminance="28000.0"/>',
    )
    out = out.replace(
        '<origin xyz="-0.01 -0.017 0.19" rpy="0.0 ${pi/2} 0.0"/>',
        '<origin xyz="0.14 0.22 0.18" rpy="0.0 0.9076 -0.14"/>',
    )
    out = out.replace(
        '<origin xyz="-0.01 0.017 0.19" rpy="0.0 ${pi/2}  0.0"/>',
        '<origin xyz="0.14 -0.22 0.18" rpy="0.0 0.9076 0.14"/>',
    )
    # Pitch onboard front camera 26 deg downward (rpy = 64deg, 0, 90deg) so pipe at 1.5-3.5m fills center-bottom frame!
    out = out.replace(
        '<origin xyz="0.45 0 0.0" rpy="1.57 0 1.57"/>',
        '<origin xyz="0.45 0 0.02" rpy="1.1170 0.0 1.5708"/>',
    )
    # Co-registered SegmentationCamera (exact same pose, resolution, FOV -> 1:1 pixel alignment)
    out = out.replace(
        '\t\t\t<ros_publisher topic="/mola_auv/camera"/>\n\t\t</sensor>',
        '\t\t\t<ros_publisher topic="/mola_auv/camera"/>\n\t\t</sensor>\n\n'
        '\t\t<sensor name="seg_camera" rate="10.0" type="segmentation">\n'
        '\t\t\t<specs resolution_x="1200" resolution_y="800" horizontal_fov="90.0"/>\n'
        '\t\t\t<rendering near="0.1" far="50.0"/>\n'
        '\t\t\t<origin xyz="0.45 0 0.02" rpy="1.1170 0.0 1.5708"/>\n'
        '\t\t\t<link name="base_link"/>\n'
        '\t\t\t<ros_publisher topic="/mola_auv/segmentation"/>\n'
        '\t\t</sensor>',
    )
    # Pitch FLS 14 deg downward to illuminate pipeline & seabed cleanly out to 18 m
    out = out.replace(
        '<origin xyz="0.3 0 0.182" rpy="${pi/2} 0 ${pi/2}"/>',
        '<origin xyz="0.3 0 0.182" rpy="1.3265 0.0 1.5708"/>',
    )
    # Update spawn position to deep subsea inspection corridor
    out = out.replace(
        '<world_transform rpy="0.0 0.0 0.0" xyz="0.0 0 6.8"/>',
        f'<world_transform rpy="0.0 0.0 {y0:.5f}" xyz="{spawn_x:.4f} {spawn_y:.4f} {spawn_z:.4f}"/>',
    )
    (SCENARIOS_DIR / "mola_auv_inspection.scn").write_text(out, encoding="utf-8")


def write_master_scenario(leak_pos: List[float]) -> None:
    """Write pipeline_inspection.scn master scenario (dark, turbid, currents, particles, full world)."""
    lx, ly, lz = leak_pos
    xml = f"""<?xml version="1.0"?>
<scenario>
    <!-- Upgraded Deep-Sea Subsea Pipeline Inspection Environment (30 m depth, dark & turbid) -->
    <environment>
        <ned latitude="41.7777" longitude="3.0333"/>

        <ocean>
            <!-- Turbid deep-sea benthic water (Jerlov 0.34) + 30m depth + twilight sun (2.0 deg):
                 lights OFF = dark abyss (only beacons glow); lights ON = hazy 1.5-4.2m beam + marine snow -->
            <water density="1031.0" jerlov="0.34"/>
            <waves height="0.0"/>
            <particles enabled="true"/>

            <!-- Gentle diagonal benthic cross-current (~0.072 m/s) -->
            <current type="uniform">
                <velocity xyz="0.04 0.06 0.0"/>
            </current>
            <!-- Upward hydrocarbon/gas-leak jet plume right at the active leaking crack -->
            <current type="jet">
                <center xyz="{lx:.3f} {ly:.3f} {lz:.3f}"/>
                <outlet radius="0.35"/>
                <velocity xyz="0.0 0.0 -0.35"/>
            </current>
        </ocean>

        <atmosphere>
            <!-- Low twilight sun (2.0 deg) + 30m turbid water => lights OFF is dark, lights ON illuminates pipe hazily -->
            <sun azimuth="35.0" elevation="2.0"/>
        </atmosphere>
    </environment>

    <!-- Materials and PBR looks (original + upgraded) -->
    <include file="$(find mola_auv_sim)/scenarios/materials_looks.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/inspection_looks.scn"/>

    <!-- Complex 16-bit bathymetry, industrial structures, beacons, mattresses, rocks, corals, tethered buoys -->
    <include file="$(find mola_auv_sim)/scenarios/inspection_seabed.scn"/>

    <!-- 82 m S-curved pipeline with bends, buried & free-span sections, flanges, anodes, and 16 defects -->
    <include file="$(find mola_auv_sim)/scenarios/inspection_pipeline.scn"/>

    <!-- 40 schooling fish + manta ray + reef shark + animated gas-leak bubble plume -->
    <include file="$(find mola_auv_sim)/scenarios/inspection_fish.scn"/>

    <!-- Upgraded MOLA AUV (pitched camera/FLS + deep-sea spotlights) -->
    <include file="$(find mola_auv_sim)/scenarios/mola_auv_inspection.scn"/>
</scenario>
"""
    (SCENARIOS_DIR / "pipeline_inspection.scn").write_text(xml, encoding="utf-8")


def write_configs(route: PipelineRoute, defects: List[Dict], structures: Dict, seed: int) -> None:
    """Export defects_ground_truth.yaml, pipeline_waypoints.yaml, and autonomy.yaml."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    gt_doc = {
        "seed": seed,
        "coordinate_frame": "NED",
        "pipeline_total_length_m": round(route.total_length, 3),
        "pipe_radius_m": 0.25,
        "defect_count": len(defects),
        "counts_by_type": {
            t: sum(1 for d in defects if d["type"] == t) for t in ("crack", "corrosion", "wear")
        },
        "structures_ned": structures,
        "defects": [
            {
                "id": d["id"],
                "type": d["type"],
                "size_tier": d["size_tier"],
                "size_m": d["size_m"],
                "s_m": d["s_m"],
                "theta_deg": d["theta_deg"],
                "position_ned": d["surface_ned"],
                "pipe_center_ned": d["pipe_center_ned"],
                "has_bubble_leak": d["has_bubble_leak"],
                "segment_tag": d["segment_tag"],
            }
            for d in defects
        ],
    }
    (CONFIG_DIR / "defects_ground_truth.yaml").write_text(
        yaml.safe_dump(gt_doc, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    # Also write simple CSV/YAML waypoint table for optional map-fallback & visualization
    wpts = []
    for s in np.arange(0.0, route.total_length + 0.01, 1.5):
        pos, yaw, slope, seg = route.sample(float(s))
        wpts.append(
            {
                "s_m": round(float(s), 2),
                "x": round(float(pos[0]), 3),
                "y": round(float(pos[1]), 3),
                "z": round(float(pos[2]), 3),
                "yaw_deg": round(math.degrees(yaw), 2),
                "tag": seg["tag"],
            }
        )
    (CONFIG_DIR / "pipeline_waypoints.yaml").write_text(
        yaml.safe_dump({"seed": seed, "waypoints": wpts}, sort_keys=False), encoding="utf-8"
    )
    # Compact CSV read directly by C++ (zero YAML dependency needed in native Windows binary)
    csv_lines = ["s_m,x,y,z,yaw_rad,tag\n"]
    for s in np.arange(0.0, route.total_length + 0.01, 1.0):
        pos, yaw, _, seg = route.sample(float(s))
        csv_lines.append(f"{s:.2f},{pos[0]:.4f},{pos[1]:.4f},{pos[2]:.4f},{yaw:.5f},{seg['tag']}\n")
    (CONFIG_DIR / "pipeline_waypoints.csv").write_text("".join(csv_lines), encoding="utf-8")

    # Autonomy parameters YAML
    autonomy_cfg = {
        "target_altitude_m": 1.15,
        "cruise_speed_mps": 0.35,
        "max_throttle_auto": 0.72,
        "vision_tracking": {
            "roi_top_frac": 0.38,
            "roi_bottom_frac": 0.96,
            "min_confidence": 0.25,
            "kp_sway": 1.10,
            "kp_yaw": 1.45,
        },
        "depth_pid": {"kp": 1.8, "kd": 1.1},
        "defect_detection": {
            "merge_radius_m": 0.75,
            "min_frames_confirm": 2,
            "match_eval_threshold_m": 0.80,
        },
    }
    (CONFIG_DIR / "autonomy.yaml").write_text(yaml.safe_dump(autonomy_cfg, sort_keys=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate complex deep-sea pipeline inspection assets & scenarios.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible generation.")
    parser.add_argument("--tex-scale", type=float, default=1.0, help="Texture resolution scale (1.0=4K, 0.5=2K).")
    parser.add_argument("--skip-textures", action="store_true", help="Reuse existing PBR textures (fast rebuild).")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    print(f"[ASSETS] Building complex subsea pipeline inspection world (seed={args.seed}, tex_scale={args.tex_scale})...")

    route = PipelineRoute(base_seabed_z=30.0)
    bathy = build_bathymetry(route, rng)
    if not args.skip_textures:
        generate_all_textures(rng, tex_scale=args.tex_scale)
    seg_files = generate_all_meshes(route)
    defects = build_defects(route, rng)

    write_inspection_looks()
    write_inspection_pipeline(route, seg_files, defects)
    structures = write_inspection_seabed(route, bathy, rng)
    bio_info = write_inspection_fish(route, defects, rng)
    write_mola_inspection_robot(route)
    write_master_scenario(bio_info["leak_pos"])
    write_configs(route, defects, structures, args.seed)

    print(
        f"[ASSETS] DONE!\n"
        f"  Pipeline length : {route.total_length:.1f} m ({len(route.segments)} segments, {len(route.joints)} flanges, 7 anodes)\n"
        f"  Defects (GT)    : {len(defects)} (5 crack [1 leaking], 6 corrosion, 5 wear)\n"
        f"  Terrain         : 160x160 m 16-bit heightmap (Z={bathy['z_min']:.2f}..{bathy['z_max']:.2f} m NED)\n"
        f"  Marine life     : {bio_info['fish_count']} fish (5 schools) + 1 Manta Ray + 1 Reef Shark + {bio_info['bubble_clusters']} gas bubble clusters\n"
        f"  Structures      : PLET + Valve Skid + Crossing Bridge + End Manifold + 3 glowing beacons + 10 mattresses + 2 physics tethered buoys\n"
        f"  Scenario        : {SCENARIOS_DIR / 'pipeline_inspection.scn'}\n"
        f"  Ground truth    : {CONFIG_DIR / 'defects_ground_truth.yaml'}"
    )


if __name__ == "__main__":
    main()
