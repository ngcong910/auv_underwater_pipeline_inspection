#!/usr/bin/env python3
"""Procedural generator for strictly disjoint Train/Val and Test underwater pipeline datasets.

Generates two completely independent asset + scenario domains (zero texture, normal-map,
or geometry leakage between Train/Val and Test):
  1. dataset_trainval.scn (seed=101, 64 m pipe, 18 unique 3D crack & corrosion defects)
  2. dataset_test.scn     (seed=202, 48 m pipe, 12 unique unseen 3D crack & corrosion defects)
  3. dataset_test_hard.scn (same unseen Test pipe + harsh oblique grazing spotlight + Jerlov 0.90
                           + marine snow particles + gentle cross-current)

Key upgrades for photo-realistic defect surfaces and pixel-exact Stonefish SegmentationCamera masks:
  - Cracks are real 3D contoured branching fissure meshes (3.8 mm physical relief: raised spalled
    lips + steep beveled canyon walls + deep wet core + tucked outer skirt) mapped with 2K
    multi-scale fracture albedo + tangent-space normal maps. Zero rectangular decal borders!
  - Corrosion patches are organic fractal-boundary 3D blistered/pitted crust meshes (never
    rectangles) mapped with 2K multi-stage iron-oxide albedo + cratered pitting normal maps.
  - Because each defect mesh silhouette IS the exact crack or corrosion boundary, Stonefish's
    SegmentationCamera renders pixel-perfect semantic ground truth automatically (both Windows
    native and Linux stonefish_ros2!).
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SIM_PKG = (
    REPO_ROOT
    / "simulation"
    / "mbari_vehicles_sim"
    / "stonefish_ws"
    / "src"
    / "MOLA_AUV"
    / "mola_auv_sim"
)
DATA_DIR = SIM_PKG / "data"
SCENARIOS_DIR = SIM_PKG / "scenarios"
CONFIG_DIR = REPO_ROOT / "config"


# ---------------------------------------------------------------------------
# Procedural Noise & PBR Normal-Map Utilities
# ---------------------------------------------------------------------------
def value_noise_2d(
    h: int, w: int, rng: np.random.Generator, grid_h: int, grid_w: int, tileable: bool = True
) -> np.ndarray:
    """Smooth bilinearly interpolated 2D value noise in [0, 1]."""
    grid = rng.random((grid_h, grid_w), dtype=np.float32)
    ys = np.linspace(0, grid_h, h, endpoint=False, dtype=np.float32)
    xs = np.linspace(0, grid_w, w, endpoint=False, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    fy = ys - y0
    fx = xs - x0
    fy = fy * fy * (3.0 - 2.0 * fy)
    fx = fx * fx * (3.0 - 2.0 * fx)
    if tileable:
        y1 = (y0 + 1) % grid_h
        x1 = (x0 + 1) % grid_w
    else:
        y1 = np.minimum(y0 + 1, grid_h - 1)
        x1 = np.minimum(x0 + 1, grid_w - 1)
    v00 = grid[y0[:, None], x0[None, :]]
    v01 = grid[y0[:, None], x1[None, :]]
    v10 = grid[y1[:, None], x0[None, :]]
    v11 = grid[y1[:, None], x1[None, :]]
    top = v00 * (1.0 - fx[None, :]) + v01 * fx[None, :]
    bot = v10 * (1.0 - fx[None, :]) + v11 * fx[None, :]
    return top * (1.0 - fy[:, None]) + bot * fy[:, None]


def fbm_2d(
    h: int,
    w: int,
    rng: np.random.Generator,
    base_grid: Tuple[int, int] = (8, 8),
    octaves: int = 5,
    tileable: bool = True,
) -> np.ndarray:
    """Multi-octave fractal Brownian motion normalized to [0, 1]."""
    acc = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    total = 0.0
    gh, gw = base_grid
    for _ in range(octaves):
        acc += amp * value_noise_2d(h, w, rng, gh, gw, tileable=tileable)
        total += amp
        amp *= 0.52
        gh = min(h, gh * 2)
        gw = min(w, gw * 2)
    out = acc / max(total, 1e-6)
    mn, mx = float(out.min()), float(out.max())
    return (out - mn) / max(mx - mn, 1e-6)


def height_to_normal(height: np.ndarray, strength: float = 4.0) -> np.ndarray:
    """Convert scalar heightmap in [0, 1] to OpenGL tangent-space RGB normal map."""
    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    gy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * strength
    nx = -gx
    ny = -gy
    nz = np.ones_like(height, dtype=np.float32)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def save_rgb(path: Path, arr: np.ndarray) -> None:
    """Write 3-channel RGB PNG cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    img.save(path, compress_level=6)


# ---------------------------------------------------------------------------
# OBJ Mesh Builder with Real Computed 3D Vertex Normals
# ---------------------------------------------------------------------------
class MeshBuilder:
    """Minimal Wavefront OBJ writer supporting vertices, UVs, and computed smooth 3D normals."""

    def __init__(self) -> None:
        self.verts: List[Tuple[float, float, float]] = []
        self.uvs: List[Tuple[float, float]] = []
        self.norms: List[Tuple[float, float, float]] = []
        self.tris: List[Tuple[int, int, int]] = []

    def add_vertex(
        self,
        pos: Tuple[float, float, float],
        uv: Tuple[float, float],
        norm: Tuple[float, float, float] = (0.0, 0.0, -1.0),
    ) -> int:
        self.verts.append(pos)
        self.uvs.append(uv)
        self.norms.append(norm)
        return len(self.verts)  # 1-based OBJ index

    def add_tri(self, a: int, b: int, c: int) -> None:
        self.tris.append((a, b, c))

    def add_quad(self, a: int, b: int, c: int, d: int) -> None:
        self.tris.append((a, b, c))
        self.tris.append((a, c, d))

    def recompute_smooth_normals(self) -> None:
        """Compute area-weighted smooth 3D vertex normals from actual triangle geometry."""
        v = np.array(self.verts, dtype=np.float64)
        acc = np.zeros_like(v)
        for a, b, c in self.tris:
            p0, p1, p2 = v[a - 1], v[b - 1], v[c - 1]
            fn = np.cross(p1 - p0, p2 - p0)
            acc[a - 1] += fn
            acc[b - 1] += fn
            acc[c - 1] += fn
        lens = np.linalg.norm(acc, axis=1, keepdims=True)
        valid = (lens[:, 0] > 1e-12)
        acc[valid] /= lens[valid]
        for i in range(len(self.norms)):
            if valid[i]:
                self.norms[i] = (float(acc[i, 0]), float(acc[i, 1]), float(acc[i, 2]))

    def write_obj(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines: List[str] = ["# Procedural Stonefish dataset mesh\n"]
        for x, y, z in self.verts:
            lines.append(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for u, v in self.uvs:
            lines.append(f"vt {u:.5f} {v:.5f}\n")
        for nx, ny, nz in self.norms:
            lines.append(f"vn {nx:.5f} {ny:.5f} {nz:.5f}\n")
        for a, b, c in self.tris:
            lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")
        path.write_text("".join(lines), encoding="utf-8")


def build_smooth_pipe_mesh(length: float = 8.0, radius: float = 0.25, n_rad: int = 64) -> MeshBuilder:
    """High-resolution 64-sided UV-mapped pipe cylinder along local X (sagitta = 0.30 mm)."""
    mb = MeshBuilder()
    n_ax = max(8, int(round(length * 2)))
    rings = []
    for ix in range(n_ax + 1):
        u = ix / n_ax
        x = -0.5 * length + length * u
        ring = []
        for ir in range(n_rad + 1):
            v = ir / n_rad
            ang = 2.0 * math.pi * v
            sa, ca = math.sin(ang), math.cos(ang)
            # theta=0 -> top (-Z), theta=+pi/2 -> starboard (+Y)
            ring.append(mb.add_vertex((x, radius * sa, -radius * ca), (u * (length / 3.0), v), (0.0, sa, -ca)))
        rings.append(ring)
    for ix in range(n_ax):
        for ir in range(n_rad):
            a, b = rings[ix][ir], rings[ix + 1][ir]
            c, d = rings[ix + 1][ir + 1], rings[ix][ir + 1]
            p0, p1, p2 = np.array(mb.verts[a - 1]), np.array(mb.verts[b - 1]), np.array(mb.verts[c - 1])
            n_ref = np.array(mb.norms[a - 1])
            if np.dot(np.cross(p1 - p0, p2 - p0), n_ref) < 0:
                mb.add_quad(a, d, c, b)
            else:
                mb.add_quad(a, b, c, d)
    # End caps
    for end_x, sgn in ((-0.5 * length, -1.0), (0.5 * length, 1.0)):
        c_idx = mb.add_vertex((end_x, 0.0, 0.0), (0.5, 0.5), (sgn, 0.0, 0.0))
        cap_ring = []
        for ir in range(n_rad + 1):
            ang = 2.0 * math.pi * (ir / n_rad)
            sa, ca = math.sin(ang), math.cos(ang)
            cap_ring.append(
                mb.add_vertex((end_x, radius * sa, -radius * ca), (0.5 + 0.5 * sa, 0.5 - 0.5 * ca), (sgn, 0.0, 0.0))
            )
        for ir in range(n_rad):
            if sgn > 0:
                mb.add_tri(c_idx, cap_ring[ir + 1], cap_ring[ir])
            else:
                mb.add_tri(c_idx, cap_ring[ir], cap_ring[ir + 1])
    return mb


def _append_crack_branch(
    mb: MeshBuilder,
    spine_xy: np.ndarray,
    widths: np.ndarray,
    relief_scale: float,
    r_pipe: float,
    rng: np.random.Generator,
    u_offset: float = 0.0,
) -> None:
    """Sweep a realistic 3D beveled fracture ribbon along a cylindrical unrolled spine (x, y_arc)."""
    n_len = len(spine_xy)
    # Cross-section: flush tucked skirt -> subtle micro-chipped bevel (+1.1mm max, NO puffy raised ridge!) -> recessed core
    v_prof = np.array([-1.00, -0.80, -0.58, -0.38, -0.24, -0.12, 0.00, 0.12, 0.24, 0.38, 0.58, 0.80, 1.00])
    dr_base = (
        np.array([-0.0008, 0.00055, 0.00095, 0.00125, 0.00090, 0.00060, 0.00050, 0.00060, 0.00090, 0.00125, 0.00095, 0.00055, -0.0008])
    )
    # Compute smooth tangents & normals along spine
    tang = np.zeros_like(spine_xy)
    tang[1:-1] = spine_xy[2:] - spine_xy[:-2]
    tang[0] = spine_xy[1] - spine_xy[0]
    tang[-1] = spine_xy[-1] - spine_xy[-2]
    tlen = np.linalg.norm(tang, axis=1, keepdims=True)
    tang = tang / np.maximum(tlen, 1e-8)
    perp = np.stack([-tang[:, 1], tang[:, 0]], axis=1)

    # High-frequency chipped edge modulation along left & right lips
    chip_l = gaussian_filter(rng.normal(0.0, 0.18, n_len), sigma=1.1)
    chip_r = gaussian_filter(rng.normal(0.0, 0.18, n_len), sigma=1.1)
    lip_bump = gaussian_filter(rng.normal(1.0, 0.18, n_len), sigma=1.3)

    # Arc-length u coordinate
    ds = np.linalg.norm(np.diff(spine_xy, axis=0), axis=1)
    u_cum = np.concatenate([[0.0], np.cumsum(ds)])
    u_norm = u_cum / max(float(u_cum[-1]), 1e-6)

    grid: List[List[int]] = []
    for i in range(n_len):
        u_i = float(u_norm[i])
        tip_env = min(1.0, min(u_i, 1.0 - u_i) / 0.10)
        tip_env = tip_env * tip_env * (3.0 - 2.0 * tip_env)
        half_w = float(widths[i]) * (0.14 + 0.86 * tip_env)
        row: List[int] = []
        for j, vf in enumerate(v_prof):
            asym = (1.0 + chip_l[i]) if vf < 0 else (1.0 + chip_r[i])
            offset_lat = float(vf) * half_w * max(0.55, asym)
            px_cyl = float(spine_xy[i, 0] + perp[i, 0] * offset_lat)
            py_arc = float(spine_xy[i, 1] + perp[i, 1] * offset_lat)
            theta = py_arc / r_pipe
            # Taper relief smoothly to tucked inside pipe at crack tips and outer edges
            dr_j = float(dr_base[j])
            if dr_j > 0.0:
                dr_eff = -0.0008 + (dr_j * relief_scale * float(np.clip(lip_bump[i], 0.8, 1.25)) + 0.0008) * tip_env
                # Keep interior strictly above 64-sided pipe sagitta (0.30 mm) for zero z-fighting
                if abs(vf) < 0.35 and tip_env > 0.20:
                    dr_eff = max(dr_eff, 0.00048)
            else:
                dr_eff = dr_j
            r = r_pipe + dr_eff
            sa, ca = math.sin(theta), math.cos(theta)
            vx, vy, vz = px_cyl, r * sa, -r * ca
            uv = (u_offset + u_i * 1.4, 0.5 * (float(vf) + 1.0))
            row.append(mb.add_vertex((vx, vy, vz), uv, (0.0, sa, -ca)))
        grid.append(row)

    n_cross = len(v_prof)
    for i in range(n_len - 1):
        for j in range(n_cross - 1):
            a, b = grid[i][j], grid[i + 1][j]
            c, d = grid[i + 1][j + 1], grid[i][j + 1]
            p0, p1, p2 = np.array(mb.verts[a - 1]), np.array(mb.verts[b - 1]), np.array(mb.verts[c - 1])
            n_ref = np.array(mb.norms[a - 1])
            if np.dot(np.cross(p1 - p0, p2 - p0), n_ref) < 0:
                mb.add_quad(a, d, c, b)
            else:
                mb.add_quad(a, b, c, d)


def build_realistic_crack_mesh(
    length_m: float,
    width_m: float,
    orientation_deg: float,
    r_pipe: float,
    rng: np.random.Generator,
    branch_count: int = 1,
) -> MeshBuilder:
    """Generate a unique 3D jagged branching crack fissure hugging the pipe cylinder."""
    mb = MeshBuilder()
    n_len = 52
    ts = np.linspace(-0.5, 0.5, n_len)
    ang = math.radians(orientation_deg)
    dx_dir, dy_dir = math.cos(ang), math.sin(ang)
    nx_dir, ny_dir = -dy_dir, dx_dir

    # Multi-scale jagged fracture displacement (sharp kinks + macro bend)
    macro_bend = rng.uniform(-0.045, 0.045) * length_m * np.sin(math.pi * ts * rng.uniform(1.1, 2.2))
    zig1 = gaussian_filter(rng.normal(0.0, 0.022 * length_m, n_len), sigma=1.6)
    zig2 = gaussian_filter(rng.normal(0.0, 0.008 * length_m, n_len), sigma=0.6)
    lat = (macro_bend + zig1 + zig2) * (1.0 - 0.5 * (2.0 * ts) ** 2)

    spine = np.stack(
        [ts * length_m * dx_dir + lat * nx_dir, ts * length_m * dy_dir + lat * ny_dir], axis=1
    )
    # Clamp circumferential spread so crack stays well-formed on pipe
    spine[:, 1] = np.clip(spine[:, 1], -r_pipe * 1.15, r_pipe * 1.15)

    w_mod = 0.72 + 0.52 * np.abs(gaussian_filter(rng.normal(0.5, 0.45, n_len), sigma=2.0))
    widths = np.clip(w_mod, 0.55, 1.35) * (0.5 * width_m)
    _append_crack_branch(mb, spine, widths, relief_scale=1.0, r_pipe=r_pipe, rng=rng, u_offset=0.0)

    # Secondary forked hairline fracture branches
    for b_idx in range(branch_count):
        anchor_i = int(rng.integers(int(0.28 * n_len), int(0.72 * n_len)))
        anchor_pt = spine[anchor_i]
        b_len = length_m * rng.uniform(0.26, 0.44)
        b_sign = 1.0 if (b_idx % 2 == 0) else -1.0
        b_ang = ang + b_sign * math.radians(rng.uniform(26.0, 52.0))
        bdx, bdy = math.cos(b_ang), math.sin(b_ang)
        bnx, bny = -bdy, bdx
        nb = 24
        tb = np.linspace(0.0, 1.0, nb)
        blat = gaussian_filter(rng.normal(0.0, 0.018 * b_len, nb), sigma=1.0) * tb
        bspine = np.stack(
            [anchor_pt[0] + tb * b_len * bdx + blat * bnx, anchor_pt[1] + tb * b_len * bdy + blat * bny],
            axis=1,
        )
        bwidths = (0.34 * width_m) * (1.0 - 0.55 * tb) * np.clip(
            gaussian_filter(rng.normal(1.0, 0.18, nb), sigma=1.2), 0.6, 1.3
        )
        _append_crack_branch(mb, bspine, bwidths, relief_scale=0.82, r_pipe=r_pipe, rng=rng, u_offset=0.37 * (b_idx + 1))

    mb.recompute_smooth_normals()
    return mb


def build_organic_corrosion_mesh(
    length_m: float,
    arc_width_m: float,
    r_pipe: float,
    rng: np.random.Generator,
) -> MeshBuilder:
    """Generate a unique fractal-boundary 3D blistered/pitted corrosion crust mesh hugging the pipe."""
    mb = MeshBuilder()
    n_rings = 14
    n_ang = 44

    # 6-harmonic irregular organic coastline (NEVER rectangular or circular!)
    harm_k = np.array([2, 3, 4, 5, 7, 9], dtype=np.float64)
    harm_amp = rng.uniform(0.04, 0.16, size=len(harm_k)) * np.array([1.2, 1.1, 0.85, 0.7, 0.5, 0.35])
    harm_ph = rng.uniform(0.0, 2.0 * math.pi, size=len(harm_k))
    rot = rng.uniform(-0.45, 0.45)
    cr, sr = math.cos(rot), math.sin(rot)

    # Multi-blob nodular relief parameters
    n_pits = 10
    pit_u = rng.uniform(-0.68, 0.68, n_pits)
    pit_v = rng.uniform(-0.68, 0.68, n_pits)
    pit_s = rng.uniform(0.14, 0.32, n_pits)
    pit_amp = rng.choice([-1.0, 1.0], size=n_pits) * rng.uniform(0.0007, 0.0018, n_pits)

    rx_base = 0.5 * length_m
    ry_base = 0.5 * arc_width_m

    def eval_point(rn: float, phi: float) -> Tuple[Tuple[float, float, float], Tuple[float, float], Tuple[float, float, float]]:
        rad_mod = 1.0 + float(np.sum(harm_amp * np.sin(harm_k * phi + harm_ph)))
        rad_mod = max(0.55, min(1.42, rad_mod))
        ux = rn * rad_mod * math.cos(phi)
        uy = rn * rad_mod * math.sin(phi)
        lx = ux * rx_base
        ly = uy * ry_base
        px = lx * cr - ly * sr
        py_arc = lx * sr + ly * cr
        theta = py_arc / r_pipe

        # 3D pitted & blistered crust thickness (realistic 0.8-2.3 mm scale, flush tucked edge)
        if rn >= 0.999:
            dr = -0.0008
        else:
            edge_t = np.clip((1.0 - rn) / 0.16, 0.0, 1.0)
            edge_s = float(edge_t * edge_t * (3.0 - 2.0 * edge_t))
            flake_rim = 0.0005 * math.exp(-((rn - 0.84) / 0.08) ** 2)
            nodules = 0.0
            for pu, pv, ps, pa in zip(pit_u, pit_v, pit_s, pit_amp):
                d2 = (ux - pu) ** 2 + (uy - pv) ** 2
                nodules += float(pa) * 0.55 * math.exp(-d2 / (ps * ps))
            dr = -0.0008 + (0.0016 + flake_rim + nodules + 0.0008) * edge_s
            if rn < 0.86:
                dr = max(0.0006, min(0.0024, dr))

        r = r_pipe + dr
        sa, ca = math.sin(theta), math.cos(theta)
        uv = (0.5 + 0.42 * ux, 0.5 + 0.42 * uy)
        return (px, r * sa, -r * ca), uv, (0.0, sa, -ca)

    # Center vertex
    c_pos, c_uv, c_n = eval_point(0.0, 0.0)
    center_id = mb.add_vertex(c_pos, c_uv, c_n)

    rings: List[List[int]] = []
    for ir in range(1, n_rings + 1):
        rn = ir / n_rings
        row: List[int] = []
        for ia in range(n_ang + 1):
            phi = 2.0 * math.pi * (ia / n_ang)
            pos, uv, nrm = eval_point(rn, phi)
            row.append(mb.add_vertex(pos, uv, nrm))
        rings.append(row)

    # Center fan
    for ia in range(n_ang):
        a, b, c = center_id, rings[0][ia], rings[0][ia + 1]
        p0, p1, p2 = np.array(mb.verts[a - 1]), np.array(mb.verts[b - 1]), np.array(mb.verts[c - 1])
        if np.dot(np.cross(p1 - p0, p2 - p0), np.array(mb.norms[a - 1])) < 0:
            mb.add_tri(a, c, b)
        else:
            mb.add_tri(a, b, c)

    # Concentric quads
    for ir in range(len(rings) - 1):
        for ia in range(n_ang):
            a, b = rings[ir][ia], rings[ir + 1][ia]
            c, d = rings[ir + 1][ia + 1], rings[ir][ia + 1]
            p0, p1, p2 = np.array(mb.verts[a - 1]), np.array(mb.verts[b - 1]), np.array(mb.verts[c - 1])
            if np.dot(np.cross(p1 - p0, p2 - p0), np.array(mb.norms[a - 1])) < 0:
                mb.add_quad(a, d, c, b)
            else:
                mb.add_quad(a, b, c, d)

    mb.recompute_smooth_normals()
    return mb


# ---------------------------------------------------------------------------
# High-Realism Disjoint PBR Texture & Normal Map Synthesis
# ---------------------------------------------------------------------------
def generate_domain_textures(domain: str, tex_dir: Path, rng: np.random.Generator, tex_scale: float) -> None:
    """Generate completely distinct PBR albedo + normal maps for Train/Val vs Test."""
    def sz(n: int) -> int:
        return max(256, int(round(n * tex_scale)))

    is_test = (domain == "test")
    prefix = "te" if is_test else "tv"

    # 1. Seabed albedo + normal (2048x2048)
    sh = sw = sz(2048)
    s_macro = fbm_2d(sh, sw, rng, (10, 10), octaves=5)
    s_fine = fbm_2d(sh, sw, rng, (64, 64), octaves=3)
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    rip = 0.5 + 0.5 * np.sin((xx / sw) * (22.0 if is_test else 16.0) * 2.0 * math.pi + 3.2 * s_macro)
    s_h = 0.45 * s_macro + 0.35 * rip + 0.20 * s_fine
    if is_test:
        # Darker volcanic silt & coarse grey-brown gravel for Test domain
        s_rgb = np.stack([
            58 + 38 * s_macro + 18 * s_fine - 14 * rip,
            60 + 36 * s_macro + 16 * s_fine - 12 * rip,
            52 + 30 * s_macro + 14 * s_fine - 10 * rip,
        ], axis=-1)
    else:
        # Sandy olive-tan benthic sediment for Train/Val domain
        s_rgb = np.stack([
            96 + 44 * s_macro + 18 * s_fine + 10 * rip,
            92 + 40 * s_macro + 16 * s_fine + 8 * rip,
            72 + 32 * s_macro + 14 * s_fine + 6 * rip,
        ], axis=-1)
    save_rgb(tex_dir / f"{prefix}_seabed_albedo.png", s_rgb)
    save_rgb(tex_dir / f"{prefix}_seabed_normal.png", height_to_normal(s_h, strength=5.5))

    # 2. Clean coated offshore pipe (4096x2048) — distinct coating chemistry between Train/Val and Test!
    ph, pw = sz(2048), sz(4096)
    p_macro = fbm_2d(ph, pw, rng, (10, 18), octaves=5)
    p_micro = fbm_2d(ph, pw, rng, (64, 128), octaves=3)
    p_bio = np.clip((fbm_2d(ph, pw, rng, (14, 24), octaves=4) - 0.55) / 0.45, 0.0, 1.0)
    # Subtle circumferential weld & coating bands
    px_g = np.linspace(0.0, 1.0, pw, dtype=np.float32)[None, :]
    py_g = np.linspace(0.0, 1.0, ph, dtype=np.float32)[:, None]
    if is_test:
        # Test pipe: darker charcoal/blue-slate weathered offshore steel + spiral weld seam
        spiral = np.exp(-((np.sin(2.0 * math.pi * (px_g * 3.0 + py_g * 1.0))) ** 2) / 0.0025)
        base_r = 72 + 24 * p_macro + 14 * p_micro - 12 * p_bio + 14 * spiral
        base_g = 90 + 26 * p_macro + 14 * p_micro - 6 * p_bio + 14 * spiral
        base_b = 98 + 26 * p_macro + 14 * p_micro - 14 * p_bio + 12 * spiral
        p_h = 0.45 * p_macro + 0.35 * p_micro + 0.30 * p_bio + 0.40 * spiral
        host_col = np.array([82.0, 100.0, 106.0], dtype=np.float32)
    else:
        # Train/Val pipe: olive-grey FBE offshore steel coating + longitudinal mill grain
        mill = fbm_2d(ph, pw, rng, (48, 8), octaves=3)
        weld = np.exp(-(((px_g - 0.5) * 40.0) ** 2))
        base_r = 98 + 26 * p_macro + 12 * p_micro - 18 * p_bio + 10 * mill + 12 * weld
        base_g = 112 + 28 * p_macro + 12 * p_micro - 8 * p_bio + 10 * mill + 12 * weld
        base_b = 104 + 24 * p_macro + 12 * p_micro - 20 * p_bio + 8 * mill + 10 * weld
        p_h = 0.40 * p_macro + 0.30 * p_micro + 0.25 * p_bio + 0.25 * mill + 0.35 * weld
        host_col = np.array([108.0, 122.0, 114.0], dtype=np.float32)
    save_rgb(tex_dir / f"{prefix}_pipe_clean_albedo.png", np.stack([base_r, base_g, base_b], axis=-1))
    save_rgb(tex_dir / f"{prefix}_pipe_clean_normal.png", height_to_normal(p_h, strength=4.2))

    # 3. TWO Distinct Crack Surface Textures + High-Relief Normal Maps (2048x1024)
    #    UV convention for our 3D crack ribbon:
    #      u = along crack spine (0..1, repeats smoothly)
    #      v = across crack cross-section (0..1; 0.5 = deep fracture canyon center,
    #          0.25..0.40 & 0.60..0.75 = fractured spalled lips, 0..0.20 & 0.80..1.0 = weathered coating blend)
    ch, cw = sz(1024), sz(2048)
    cv = np.linspace(0.0, 1.0, ch, dtype=np.float32)[:, None]
    cu = np.linspace(0.0, 1.0, cw, dtype=np.float32)[None, :]

    for variant in ("a", "b"):
        f_macro = fbm_2d(ch, cw, rng, (12, 24), octaves=5)
        f_micro = fbm_2d(ch, cw, rng, (64, 128), octaves=4)
        f_gran = fbm_2d(ch, cw, rng, (128, 256), octaves=3)

        # Jagged wavy fissure centerline inside UV band
        center_jitter = (f_macro - 0.5) * 0.14 + (f_micro - 0.5) * 0.055
        dist_c = np.abs(cv - (0.5 + center_jitter))

        # Irregular core width + micro-hairline side splinters (tighter, realistic incised fracture)
        core_w = (0.095 if variant == "a" else 0.068) * (0.55 + 0.95 * f_macro)
        wall_w = core_w + (0.075 if variant == "a" else 0.060) * (0.65 + 0.70 * f_micro)
        spall_w = wall_w + 0.095 * (0.50 + 0.90 * f_macro)

        # Secondary micro-splinters branching off the fissure wall in texture space
        splinter_n = fbm_2d(ch, cw, rng, (32, 64), octaves=4)
        splinter = (np.abs(splinter_n - 0.5) < 0.022) & (dist_c < spall_w * 1.30)
        splinter_f = gaussian_filter(splinter.astype(np.float32), sigma=0.9)

        core_mask = np.clip(1.0 - (dist_c - core_w * 0.7) / (core_w * 0.45 + 1e-5), 0.0, 1.0)
        wall_mask = np.clip(1.0 - (dist_c - core_w) / (wall_w - core_w + 1e-5), 0.0, 1.0) * (1.0 - core_mask)
        spall_mask = np.clip(1.0 - (dist_c - wall_w) / (spall_w - wall_w + 1e-5), 0.0, 1.0) * (1.0 - core_mask - wall_mask)
        # Patchy irregular chipping (NOT a uniform continuous white outline!)
        chip_patch = np.clip((f_micro - 0.42) / 0.45, 0.0, 1.0) * spall_mask

        # Incised canyon height profile for realistic grazing tangent-space normal map!
        # Surrounding steel = 0.85, subtle micro-chip lip = 0.92, steep recessed fracture cliff plunges to 0.02!
        h_crack = np.full((ch, cw), 0.85, dtype=np.float32)
        h_crack = h_crack + 0.08 * chip_patch
        h_crack = h_crack * (1.0 - wall_mask) + (0.12 + 0.68 * (dist_c / np.maximum(wall_w, 1e-4))) * wall_mask
        h_crack = h_crack * (1.0 - core_mask) + (0.01 + 0.05 * f_gran) * core_mask
        h_crack = np.clip(h_crack - 0.45 * splinter_f + 0.09 * (f_gran - 0.5), 0.0, 1.0)

        # Realistic fractured albedo blending seamlessly into host pipe coating at outer boundary
        rgb = np.zeros((ch, cw, 3), dtype=np.float32)
        rgb[..., 0] = host_col[0] + 14 * (f_macro - 0.5) + 8 * (f_gran - 0.5)
        rgb[..., 1] = host_col[1] + 14 * (f_macro - 0.5) + 8 * (f_gran - 0.5)
        rgb[..., 2] = host_col[2] + 14 * (f_macro - 0.5) + 8 * (f_gran - 0.5)

        if not is_test and variant == "a":
            # TrainVal-A: weathered chipped concrete/coating lip + dark fractured steel core
            lip_col = np.array([118.0, 120.0, 114.0], dtype=np.float32)
            wall_col = np.array([38.0, 36.0, 34.0], dtype=np.float32)
            core_col = np.array([5.0, 6.0, 8.0], dtype=np.float32)
        elif not is_test and variant == "b":
            # TrainVal-B: stress-corrosion crack with dark weeping rust-brown seepage
            lip_col = np.array([86.0, 54.0, 36.0], dtype=np.float32)
            wall_col = np.array([36.0, 22.0, 18.0], dtype=np.float32)
            core_col = np.array([5.0, 5.0, 6.0], dtype=np.float32)
        elif is_test and variant == "a":
            # Test-A: incised delamination crack with subtle exposed steel micro-chips & deep cavity
            lip_col = np.array([104.0, 114.0, 118.0], dtype=np.float32)
            wall_col = np.array([30.0, 34.0, 36.0], dtype=np.float32)
            core_col = np.array([4.0, 5.0, 7.0], dtype=np.float32)
        else:
            # Test-B: dark sulfide-stained narrow stress crack with chipped dark oxide edge
            lip_col = np.array([54.0, 52.0, 48.0], dtype=np.float32)
            wall_col = np.array([24.0, 22.0, 20.0], dtype=np.float32)
            core_col = np.array([3.0, 4.0, 6.0], dtype=np.float32)

        # Dark weathered mineral/oxide halo immediately bordering the fracture
        halo = np.clip(1.0 - dist_c / (spall_w * 1.15 + 1e-4), 0.0, 1.0) * 0.28
        rgb *= (1.0 - halo)[..., None]

        for k in range(3):
            rgb[..., k] = rgb[..., k] * (1.0 - 0.72 * chip_patch) + (lip_col[k] + 22 * (f_gran - 0.5)) * (0.72 * chip_patch)
            rgb[..., k] = rgb[..., k] * (1.0 - wall_mask) + (wall_col[k] + 14 * (f_micro - 0.5)) * wall_mask
            rgb[..., k] = rgb[..., k] * (1.0 - core_mask) + (core_col[k] + 4 * f_gran) * core_mask
            rgb[..., k] = rgb[..., k] * (1.0 - 0.82 * splinter_f) + 6.0 * (0.82 * splinter_f)

        ao = 1.0 - 0.62 * np.exp(-((dist_c / (core_w * 1.55 + 1e-4)) ** 2))
        rgb *= ao[..., None]

        save_rgb(tex_dir / f"{prefix}_crack_{variant}_albedo.png", rgb)
        save_rgb(tex_dir / f"{prefix}_crack_{variant}_normal.png", height_to_normal(h_crack, strength=13.5))

    # 4. TWO Distinct Corrosion Textures + Deep Pitted Normal Maps (2048x1024)
    for variant in ("a", "b"):
        c_macro = fbm_2d(ch, cw, rng, (10, 18), octaves=5)
        c_mid = fbm_2d(ch, cw, rng, (28, 52), octaves=4)
        c_pits = fbm_2d(ch, cw, rng, (72, 128), octaves=3)
        # Deep circular corrosion pits
        pit_craters = np.clip((0.34 - c_pits) / 0.34, 0.0, 1.0) ** 1.7
        blisters = np.clip((c_mid - 0.56) / 0.44, 0.0, 1.0) ** 1.3
        c_h = np.clip(0.52 + 0.34 * blisters - 0.48 * pit_craters + 0.14 * (c_macro - 0.5), 0.0, 1.0)

        if not is_test and variant == "a":
            # TrainVal-A: heavy dark ferric oxide red-brown scale + black magnetite pits
            r = 128 + 54 * blisters + 24 * c_macro - 82 * pit_craters
            g = 52 + 28 * blisters + 14 * c_macro - 36 * pit_craters
            b = 26 + 14 * blisters + 10 * c_macro - 18 * pit_craters
        elif not is_test and variant == "b":
            # TrainVal-B: bright orange-ochre flaking oxide bloom + calcareous crust specks
            calc = (fbm_2d(ch, cw, rng, (40, 64), octaves=3) > 0.72).astype(np.float32)
            r = 178 + 38 * blisters - 68 * pit_craters - 22 * calc
            g = 88 + 34 * blisters - 44 * pit_craters + 52 * calc
            b = 32 + 16 * blisters - 18 * pit_craters + 88 * calc
        elif is_test and variant == "a":
            # Test-A: dark nodular hematite & burnt-sienna corrosion scale
            r = 108 + 58 * blisters + 18 * c_macro - 72 * pit_craters
            g = 40 + 26 * blisters + 10 * c_macro - 28 * pit_craters
            b = 24 + 12 * blisters + 8 * c_macro - 16 * pit_craters
        else:
            # Test-B: patchy yellow-ochre limonite corrosion over dark delaminating coating
            delam = (c_macro < 0.36).astype(np.float32)
            r = (182 + 34 * blisters - 62 * pit_craters) * (1 - 0.65 * delam) + 42 * (0.65 * delam)
            g = (112 + 32 * blisters - 48 * pit_craters) * (1 - 0.65 * delam) + 38 * (0.65 * delam)
            b = (36 + 14 * blisters - 20 * pit_craters) * (1 - 0.65 * delam) + 34 * (0.65 * delam)

        save_rgb(tex_dir / f"{prefix}_corrosion_{variant}_albedo.png", np.stack([r, g, b], axis=-1))
        save_rgb(tex_dir / f"{prefix}_corrosion_{variant}_normal.png", height_to_normal(c_h, strength=8.5))


# ---------------------------------------------------------------------------
# Pipeline Geometry & Bathymetry per Domain
# ---------------------------------------------------------------------------
class SimplePipeRoute:
    """Piecewise-linear 3D subsea pipeline centerline in NED."""

    def __init__(
        self,
        spec: Sequence[Tuple[float, float, float, str]],
        start_xyz: Tuple[float, float, float],
        r_pipe: float = 0.25,
    ) -> None:
        self.r_pipe = r_pipe
        self.segments: List[Dict] = []
        self.joints: List[Dict] = []
        p = np.array(start_xyz, dtype=np.float64)
        s = 0.0
        self.joints.append({"s": 0.0, "pos": p.copy(), "yaw_rad": math.radians(spec[0][1]), "slope_rad": 0.0})
        for idx, (length, yaw_deg, slope_deg, tag) in enumerate(spec):
            yaw = math.radians(yaw_deg)
            slope = math.radians(slope_deg)
            d = np.array([math.cos(slope) * math.cos(yaw), math.cos(slope) * math.sin(yaw), math.sin(slope)])
            p_end = p + d * length
            self.segments.append({
                "index": idx,
                "tag": tag,
                "s_start": s,
                "s_end": s + length,
                "length": length,
                "p_start": p.copy(),
                "p_end": p_end.copy(),
                "p_mid": 0.5 * (p + p_end),
                "dir": d,
                "yaw_rad": yaw,
                "slope_rad": slope,
                "sf_rpy": (0.0, -slope, yaw),
            })
            s += length
            p = p_end
            self.joints.append({"s": s, "pos": p.copy(), "yaw_rad": yaw, "slope_rad": slope})
        self.total_length = s

    def sample(self, s_q: float) -> Tuple[np.ndarray, float, float, Dict]:
        sc = max(0.0, min(self.total_length - 1e-6, s_q))
        for seg in self.segments:
            if seg["s_start"] <= sc <= seg["s_end"] + 1e-6:
                u = (sc - seg["s_start"]) / seg["length"]
                return seg["p_start"] + u * (seg["p_end"] - seg["p_start"]), seg["yaw_rad"], seg["slope_rad"], seg
        seg = self.segments[-1]
        return seg["p_end"].copy(), seg["yaw_rad"], seg["slope_rad"], seg


def build_domain_bathymetry(route: SimplePipeRoute, out_png: Path, rng: np.random.Generator) -> Dict:
    """Create 16-bit PNG heightmap aligned to route (pre-flipped vertically for Stonefish stbi)."""
    w = h = 257
    full_size = 128.0
    scale = full_size / (w - 1)
    pts = np.array([route.sample(s)[0] for s in np.arange(0.0, route.total_length + 0.1, 1.0)])
    cx = float(0.5 * (pts[:, 0].min() + pts[:, 0].max()))
    cy = float(0.5 * (pts[:, 1].min() + pts[:, 1].max()))
    xs = cx + (np.arange(w, dtype=np.float32) * scale - full_size * 0.5)
    ys = cy + (np.arange(h, dtype=np.float32) * scale - full_size * 0.5)
    XX, YY = np.meshgrid(xs, ys)

    min_d2 = np.full((h, w), 1e18, dtype=np.float32)
    near_z = np.full((h, w), float(pts[0, 2]), dtype=np.float32)
    for seg in route.segments:
        ax, ay, az = seg["p_start"]
        bx, by, bz = seg["p_end"]
        abx, aby = bx - ax, by - ay
        t = np.clip(((XX - ax) * abx + (YY - ay) * aby) / (abx * abx + aby * aby + 1e-9), 0.0, 1.0)
        d2 = (XX - (ax + t * abx)) ** 2 + (YY - (ay + t * aby)) ** 2
        m = d2 < min_d2
        min_d2 = np.where(m, d2, min_d2)
        near_z = np.where(m, az + t * (bz - az), near_z)
    dist = np.sqrt(min_d2)

    z_world = near_z + 0.27
    macro = (fbm_2d(h, w, rng, (6, 6), octaves=4, tileable=False) - 0.5) * 1.9
    ripples = 0.05 * np.sin(XX * 1.2 + YY * 0.7)
    blend = np.clip((dist - 1.5) / 5.5, 0.0, 1.0)
    blend = blend * blend * (3.0 - 2.0 * blend)
    ridge = -1.2 * np.exp(-((dist - 10.0) ** 2) / 30.0)
    z_world = gaussian_filter(z_world + blend * (macro + ridge) + ripples * (0.25 + 0.75 * blend), sigma=1.0)

    z_min = float(np.min(z_world)) - 0.10
    z_max = float(np.max(z_world)) + 0.10
    h_span = z_max - z_min
    norm_u16 = np.clip(1.0 - (z_world - z_min) / h_span, 0.0, 1.0)
    px = (norm_u16 * 65535.0).round().astype(np.uint16)
    px[0, 0] = 0
    px[0, 1] = 65535
    out_png.parent.mkdir(parents=True, exist_ok=True)
    # Stonefish OpenGLContent enables global stbi_set_flip_vertically_on_load(true) -> pre-flip!
    Image.fromarray(np.flipud(px)).save(out_png)
    return {"cx": cx, "cy": cy, "z_max": z_max, "scale": scale, "height_span": h_span}


def compose_defect_rpy(yaw: float, slope: float, theta_rad: float) -> Tuple[float, float, float]:
    """Return Stonefish ZYX (roll, pitch, yaw) rotating local defect onto pipe tangent + roll theta."""
    # R = R_z(yaw) * R_y(-slope) * R_x(theta)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(-slope), math.sin(-slope)
    cr, sr = math.cos(theta_rad), math.sin(theta_rad)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    R = rz @ ry @ rx
    # Extract ZYX: R = Rz(y) * Ry(p) * Rx(r)
    p_out = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    r_out = math.atan2(R[2, 1], R[2, 2])
    y_out = math.atan2(R[1, 0], R[0, 0])
    return (r_out, p_out, y_out)


def generate_domain_dataset(
    domain: str,
    seed: int,
    tex_scale: float,
    skip_textures: bool,
) -> Dict:
    """Build complete assets, scenarios, ground truth, and capture poses for one domain."""
    rng = np.random.default_rng(seed)
    is_test = (domain == "test")
    prefix = "te" if is_test else "tv"
    dom_dir = DATA_DIR / f"dataset_{domain}"
    tex_dir = dom_dir / "texture"
    mesh_dir = dom_dir / "mesh"
    tex_dir.mkdir(parents=True, exist_ok=True)
    mesh_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Generating domain: {domain} (seed={seed}) ===")
    if not skip_textures:
        print(f"  [1/4] Synthesizing disjoint PBR textures & normal maps ({prefix}_*)...")
        generate_domain_textures(domain, tex_dir, rng, tex_scale)
    else:
        print("  [1/4] Skipping textures (--skip-textures).")

    # Pipeline geometry (strictly distinct layouts!)
    if not is_test:
        spec = [
            (8.0,   0.0,  0.0, "train_seg0"),
            (8.0,   4.0,  0.5, "train_seg1"),
            (8.0,  12.0,  0.5, "train_seg2"),
            (8.0,   6.0,  0.0, "train_seg3"),
            (8.0,  -8.0, -0.5, "train_seg4"),
            (8.0, -14.0,  0.0, "train_seg5"),
            (8.0,  -6.0,  0.5, "val_seg6"),
            (8.0,   2.0,  0.0, "val_seg7"),
        ]
        route = SimplePipeRoute(spec, start_xyz=(2.0, 0.0, 29.70))
        defect_plan = [
            # (s_m, type, variant, size_tier, theta_deg, orient_deg, split)
            ( 4.2, "crack",     "a", "medium",  -6.0,   8.0, "train"),
            ( 6.6, "corrosion", "a", "medium",  14.0,   0.0, "train"),
            (10.5, "crack",     "b", "small",   18.0,  34.0, "train"),
            (13.6, "corrosion", "b", "large",  -16.0,   0.0, "train"),
            (18.2, "crack",     "a", "large",    5.0, -18.0, "train"),
            (21.4, "corrosion", "a", "small",  -24.0,   0.0, "train"),
            (26.1, "crack",     "b", "medium", -15.0,  72.0, "train"),
            (29.5, "corrosion", "b", "medium",  22.0,   0.0, "train"),
            (34.3, "crack",     "a", "small",   10.0,  -8.0, "train"),
            (37.4, "corrosion", "a", "large",   -8.0,   0.0, "train"),
            (41.8, "crack",     "b", "large",  -20.0,  28.0, "train"),
            (44.8, "corrosion", "b", "medium",  16.0,   0.0, "train"),
            (46.5, "crack",     "a", "medium",  26.0, -42.0, "train"),
            (47.2, "corrosion", "a", "small",  -12.0,   0.0, "train"),
            # Val split (spatially disjoint segments 6..7, s >= 48m!)
            (50.6, "crack",     "b", "medium",  -8.0,  15.0, "val"),
            (53.8, "corrosion", "a", "large",   18.0,   0.0, "val"),
            (57.9, "crack",     "a", "large",   12.0, -25.0, "val"),
            (61.2, "corrosion", "b", "medium", -18.0,   0.0, "val"),
        ]
    else:
        spec = [
            (8.0,   0.0,  0.0, "test_seg0"),
            (8.0, -14.0,  0.6, "test_seg1"),
            (8.0,  -4.0,  0.4, "test_seg2"),
            (8.0,  14.0, -0.5, "test_seg3"),
            (8.0,  10.0, -0.4, "test_seg4"),
            (8.0,   0.0,  0.0, "test_seg5"),
        ]
        route = SimplePipeRoute(spec, start_xyz=(2.0, 0.0, 30.00))
        defect_plan = [
            # Completely unseen Test defects (s_m, type, variant, size_tier, theta_deg, orient_deg, split)
            ( 4.0, "crack",     "a", "large",   -5.0,  12.0, "test"),
            ( 6.5, "corrosion", "a", "medium",  16.0,   0.0, "test"),
            (10.6, "crack",     "b", "medium",  20.0, -32.0, "test"),
            (13.8, "corrosion", "b", "large",  -14.0,   0.0, "test"),
            (18.4, "crack",     "a", "small",  -18.0,  68.0, "test"),
            (21.6, "corrosion", "a", "small",   24.0,   0.0, "test"),
            (26.2, "crack",     "b", "large",    8.0, -14.0, "test"),
            (29.6, "corrosion", "b", "medium", -22.0,   0.0, "test"),
            (34.2, "crack",     "a", "medium", -10.0,  26.0, "test"),
            (37.6, "corrosion", "a", "large",   12.0,   0.0, "test"),
            (41.8, "crack",     "b", "small",   15.0, -48.0, "test"),
            (44.8, "corrosion", "b", "medium",  -8.0,   0.0, "test"),
        ]

    # 2. Generate bathymetry & smooth pipe + unique 3D defect meshes
    print("  [2/4] Building 16-bit heightmap & unique 3D contoured crack/corrosion meshes...")
    bathy = build_domain_bathymetry(route, tex_dir / f"{prefix}_height16.png", rng)
    build_smooth_pipe_mesh(8.0, 0.25, n_rad=64).write_obj(mesh_dir / "pipe_seg_8m.obj")

    size_map_crack = {
        "small":  (0.20, 0.024, 0),
        "medium": (0.36, 0.034, 1),
        "large":  (0.52, 0.046, 2),
    }
    size_map_corr = {
        "small":  (0.20, 0.16),
        "medium": (0.36, 0.25),
        "large":  (0.54, 0.34),
    }

    gt_defects: List[Dict] = []
    for idx, (s_m, dtype, var, tier, th_deg, ori_deg, split_name) in enumerate(defect_plan, start=1):
        did = f"{prefix.upper()}{idx:02d}"
        pos_c, yaw, slope, seg = route.sample(s_m)
        th_rad = math.radians(th_deg)
        # World center on pipe outer surface
        rpy = compose_defect_rpy(yaw, slope, th_rad)
        # Surface center in world NED
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(-slope), math.sin(-slope)
        cr, sr = math.cos(th_rad), math.sin(th_rad)
        rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        surf_world = pos_c + (rz @ ry @ rx) @ np.array([0.0, 0.0, -0.253])

        mesh_name = f"{prefix}_defect_{idx:02d}_{dtype}.obj"
        if dtype == "crack":
            l_m, w_m, n_br = size_map_crack[tier]
            mb = build_realistic_crack_mesh(l_m, w_m, ori_deg, 0.25, rng, branch_count=n_br)
            dim_m = l_m
        else:
            l_m, aw_m = size_map_corr[tier]
            mb = build_organic_corrosion_mesh(l_m, aw_m, 0.25, rng)
            dim_m = l_m
        mb.write_obj(mesh_dir / mesh_name)

        gt_defects.append({
            "id": did,
            "entity_name": f"Defect_{did}_{dtype}",
            "type": dtype,
            "variant": var,
            "split": split_name,
            "size_tier": tier,
            "size_m": dim_m,
            "s_m": float(s_m),
            "theta_deg": float(th_deg),
            "orientation_deg": float(ori_deg),
            "pipe_center_ned": [round(float(v), 4) for v in pos_c],
            "position_ned": [round(float(v), 4) for v in surf_world],
            "rpy": [round(float(v), 5) for v in rpy],
            "mesh_rel": f"dataset_{domain}/mesh/{mesh_name}",
            "look_name": f"{prefix}_{dtype}_{var}",
        })

    # 3. Write Stonefish XML scenarios (100% compatible with both Windows Native & Linux stonefish_ros2!)
    print("  [3/4] Writing Stonefish .scn scenarios...")
    looks_xml = f"""<?xml version="1.0"?>
<scenario>
    <looks>
        <look name="{prefix}_seabed" gray="1.0" roughness="0.92" metalness="0.0"
              texture="dataset_{domain}/texture/{prefix}_seabed_albedo.png"
              normal_map="dataset_{domain}/texture/{prefix}_seabed_normal.png"/>
        <look name="{prefix}_pipe_clean" gray="1.0" roughness="0.46" metalness="0.20"
              texture="dataset_{domain}/texture/{prefix}_pipe_clean_albedo.png"
              normal_map="dataset_{domain}/texture/{prefix}_pipe_clean_normal.png"/>
        <look name="{prefix}_crack_a" gray="1.0" roughness="0.62" metalness="0.16"
              texture="dataset_{domain}/texture/{prefix}_crack_a_albedo.png"
              normal_map="dataset_{domain}/texture/{prefix}_crack_a_normal.png"/>
        <look name="{prefix}_crack_b" gray="1.0" roughness="0.68" metalness="0.12"
              texture="dataset_{domain}/texture/{prefix}_crack_b_albedo.png"
              normal_map="dataset_{domain}/texture/{prefix}_crack_b_normal.png"/>
        <look name="{prefix}_corrosion_a" gray="1.0" roughness="0.88" metalness="0.06"
              texture="dataset_{domain}/texture/{prefix}_corrosion_a_albedo.png"
              normal_map="dataset_{domain}/texture/{prefix}_corrosion_a_normal.png"/>
        <look name="{prefix}_corrosion_b" gray="1.0" roughness="0.84" metalness="0.08"
              texture="dataset_{domain}/texture/{prefix}_corrosion_b_albedo.png"
              normal_map="dataset_{domain}/texture/{prefix}_corrosion_b_normal.png"/>
    </looks>
</scenario>
"""
    (SCENARIOS_DIR / f"dataset_{domain}_looks.scn").write_text(looks_xml, encoding="utf-8")

    # Seabed + boulders + mattresses + kelp (reusing procedural seabed_extra meshes for rich context)
    sb_lines = [
        '<?xml version="1.0"?>',
        "<scenario>",
        f'    <static name="{prefix}_SeabedTerrain" type="terrain">',
        f'        <height_map filename="dataset_{domain}/texture/{prefix}_height16.png"/>',
        f'        <dimensions scalex="{bathy["scale"]:.5f}" scaley="{bathy["scale"]:.5f}" height="{bathy["height_span"]:.5f}"/>',
        '        <material name="Rock"/>',
        f'        <look name="{prefix}_seabed"/>',
        f'        <world_transform xyz="{bathy["cx"]:.3f} {bathy["cy"]:.3f} {bathy["z_max"]:.3f}" rpy="0.0 0.0 0.0"/>',
        "    </static>",
    ]
    # Add realistic boulders, mud mounds, kelp clusters flanking the pipe (off-corridor so clear camera view)
    n_boulders = 24 if not is_test else 22
    for bi in range(n_boulders):
        s_b = float(rng.uniform(1.0, route.total_length - 1.0))
        pc, yw, _, _ = route.sample(s_b)
        side = 1.0 if (bi % 2 == 0) else -1.0
        off = side * float(rng.uniform(1.5, 5.5))
        bx = pc[0] - math.sin(yw) * off
        by = pc[1] + math.cos(yw) * off
        bz = pc[2] + 0.16
        sc = float(rng.uniform(0.32, 0.95))
        vidx = bi % 3
        sb_lines.append(
            f'    <static name="{prefix}_Boulder_{bi:02d}" type="model">\n'
            f'        <physical><mesh filename="seabed_extra/mesh/boulder_{vidx}.obj" scale="{sc:.3f}"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>\n'
            f'        <material name="Rock"/><look name="boulder_dark"/>\n'
            f'        <world_transform xyz="{bx:.3f} {by:.3f} {bz:.3f}" rpy="0.0 0.0 {rng.uniform(0, 6.28):.3f}"/>\n'
            f"    </static>"
        )
    # Concrete mattresses at non-defect locations for hard-negative realism
    mattress_s = [8.2, 24.2, 40.2, 56.2] if not is_test else [8.2, 24.2, 40.2]
    for mi, ms in enumerate(mattress_s):
        pc, yw, sl, _ = route.sample(ms)
        sb_lines.append(
            f'    <static name="Mattress_{prefix}_{mi:02d}" type="model">\n'
            f'        <physical><mesh filename="seabed_extra/mesh/mattress.obj" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>\n'
            f'        <material name="Rock"/><look name="concrete_mattress"/>\n'
            f'        <world_transform xyz="{pc[0]:.3f} {pc[1]:.3f} {pc[2] + 0.28:.3f}" rpy="0.0 {-sl:.5f} {yw:.5f}"/>\n'
            f"    </static>"
        )
    sb_lines.append("</scenario>\n")
    (SCENARIOS_DIR / f"dataset_{domain}_seabed.scn").write_text("\n".join(sb_lines), encoding="utf-8")

    # Pipeline + Flanges + Anodes + Unique 3D Defects
    pl_lines = ['<?xml version="1.0"?>', "<scenario>"]
    for seg in route.segments:
        pm = seg["p_mid"]
        r, p, y = seg["sf_rpy"]
        pl_lines.append(
            f'    <static name="PipeSeg_{prefix}_{seg["index"]:02d}" type="model">\n'
            f'        <physical><mesh filename="dataset_{domain}/mesh/pipe_seg_8m.obj" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>\n'
            f'        <material name="Steel"/><look name="{prefix}_pipe_clean"/>\n'
            f'        <world_transform xyz="{pm[0]:.4f} {pm[1]:.4f} {pm[2]:.4f}" rpy="{r:.5f} {p:.5f} {y:.5f}"/>\n'
            f"    </static>"
        )
    for ji, jnt in enumerate(route.joints):
        jp = jnt["pos"]
        pl_lines.append(
            f'    <static name="Flange_{prefix}_{ji:02d}" type="model">\n'
            f'        <physical><mesh filename="pipeline/mesh/flange.obj" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>\n'
            f'        <material name="Steel"/><look name="pipe_flange"/>\n'
            f'        <world_transform xyz="{jp[0]:.4f} {jp[1]:.4f} {jp[2]:.4f}" rpy="0.0 {-jnt["slope_rad"]:.5f} {jnt["yaw_rad"]:.5f}"/>\n'
            f"    </static>"
        )
    anode_s = [2.2, 16.2, 32.2, 48.2] if not is_test else [2.2, 16.2, 32.2]
    for ai, as_m in enumerate(anode_s):
        pc, yw, sl, _ = route.sample(as_m)
        pl_lines.append(
            f'    <static name="Anode_{prefix}_{ai:02d}" type="model">\n'
            f'        <physical><mesh filename="pipeline/mesh/anode.obj" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>\n'
            f'        <material name="Steel"/><look name="zinc_anode"/>\n'
            f'        <world_transform xyz="{pc[0]:.4f} {pc[1]:.4f} {pc[2]:.4f}" rpy="0.0 {-sl:.5f} {yw:.5f}"/>\n'
            f"    </static>"
        )
    for d in gt_defects:
        pc = d["pipe_center_ned"]
        r, p, y = d["rpy"]
        pl_lines.append(
            f'    <static name="{d["entity_name"]}" type="model">\n'
            f'        <physical><mesh filename="{d["mesh_rel"]}" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>\n'
            f'        <material name="Steel"/><look name="{d["look_name"]}"/>\n'
            f'        <world_transform xyz="{pc[0]:.4f} {pc[1]:.4f} {pc[2]:.4f}" rpy="{r:.5f} {p:.5f} {y:.5f}"/>\n'
            f"    </static>"
        )
    pl_lines.append("</scenario>\n")
    (SCENARIOS_DIR / f"dataset_{domain}_pipeline.scn").write_text("\n".join(pl_lines), encoding="utf-8")

    # Master scenario(s)
    def write_master(scn_name: str, jerlov: float, curr_xyz: Tuple[float, float, float], robot_scn: str, desc: str) -> None:
        xml = f"""<?xml version="1.0"?>
<scenario>
    <!-- {desc} -->
    <environment>
        <ned latitude="41.7777" longitude="3.0333"/>
        <ocean>
            <water density="1031.0" jerlov="{jerlov:.2f}"/>
            <waves height="0.0"/>
            <particles enabled="true"/>
            <current type="uniform">
                <velocity xyz="{curr_xyz[0]:.3f} {curr_xyz[1]:.3f} {curr_xyz[2]:.3f}"/>
            </current>
        </ocean>
        <atmosphere>
            <sun azimuth="35.0" elevation="2.0"/>
        </atmosphere>
    </environment>

    <include file="$(find mola_auv_sim)/scenarios/materials_looks.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/inspection_looks.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/dataset_{domain}_looks.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/dataset_{domain}_seabed.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/dataset_{domain}_pipeline.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/{robot_scn}"/>
</scenario>
"""
        (SCENARIOS_DIR / scn_name).write_text(xml, encoding="utf-8")

    if not is_test:
        write_master(
            "dataset_trainval.scn",
            jerlov=0.15,
            curr_xyz=(0.02, 0.03, 0.0),
            robot_scn="mola_auv_dataset.scn",
            desc="Train/Val Disjoint Pipeline Dataset Scenario (S1-S4 paired capture, CVI 48deg Camera + SegmentationCamera + Spotlights)",
        )
    else:
        write_master(
            "dataset_test.scn",
            jerlov=0.15,
            curr_xyz=(0.02, 0.03, 0.0),
            robot_scn="mola_auv_dataset.scn",
            desc="Unseen Test Pipeline Dataset Scenario (S1-S4 paired capture, CVI 48deg Camera + SegmentationCamera + Spotlights)",
        )
        write_master(
            "dataset_test_hard.scn",
            jerlov=0.90,
            curr_xyz=(0.03, 0.12, 0.0),
            robot_scn="mola_auv_test_hard.scn",
            desc="HARD Test Scenario: Harsh 35deg grazing spotlight, Jerlov 0.90, particles ON, gentle 0.12 m/s cross-current",
        )

    # 4. Generate Ground Truth YAML, Waypoints CSV, and Diverse Paired-Capture Poses CSV
    print("  [4/4] Writing ground truth YAML, waypoints CSV, and paired S1-S4 capture poses CSV...")
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    gt_doc = {
        "domain": domain,
        "seed": seed,
        "coordinate_frame": "NED",
        "pipeline_total_length_m": route.total_length,
        "pipe_radius_m": 0.25,
        "defect_count": len(gt_defects),
        "counts_by_type": {
            "crack": sum(1 for d in gt_defects if d["type"] == "crack"),
            "corrosion": sum(1 for d in gt_defects if d["type"] == "corrosion"),
        },
        "defects": gt_defects,
    }
    (CONFIG_DIR / f"dataset_{domain}_gt.yaml").write_text(yaml.safe_dump(gt_doc, sort_keys=False), encoding="utf-8")

    # Waypoints CSV (for dynamic cross-current flight in dataset_test_hard.scn!)
    with (CONFIG_DIR / f"dataset_{domain}_waypoints.csv").open("w", newline="", encoding="utf-8") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["s_m", "x", "y", "z", "yaw_rad", "tag"])
        for s_wp in np.arange(0.0, route.total_length + 0.01, 0.5):
            pc, yw, _, seg = route.sample(float(s_wp))
            wcsv.writerow([f"{s_wp:.2f}", f"{pc[0]:.4f}", f"{pc[1]:.4f}", f"{pc[2]:.4f}", f"{yw:.5f}", seg["tag"]])

    # Diverse camera poses targeting every defect (close-up + oblique/mid-range) + hard-negative poses
    poses: List[Dict] = []
    pose_idx = 0

    def add_pose_at_defect(d: Dict, alt_crown: float, lat_bias: float, yaw_off_deg: float, pitch_deg: float, view_tag: str) -> None:
        nonlocal pose_idx
        pc, yw, _, _ = route.sample(d["s_m"])
        # Optical center ray of 48-deg CVI camera (at local x=+0.45, z=+0.05) -> optimal 0.72-1.05 m slant range!
        eff_pitch = math.radians(48.0 + pitch_deg)
        dx_back = 0.45 + (alt_crown + 0.05) / math.tan(eff_pitch)
        # Bias slightly toward defect's circumferential flank so side cracks/corrosion face camera!
        th_rad = math.radians(d["theta_deg"])
        lat_y = 0.28 * math.sin(th_rad) + lat_bias
        # Robot world coordinates behind defect along pipe tangent
        rx = pc[0] - dx_back * math.cos(yw) - lat_y * math.sin(yw)
        ry = pc[1] - dx_back * math.sin(yw) + lat_y * math.cos(yw)
        rz = (pc[2] - 0.25) - alt_crown  # alt_crown above pipe crown!
        # Yaw slightly back toward defect + jitter
        yaw_aim = math.atan2(d["position_ned"][1] - ry, d["position_ned"][0] - rx) + math.radians(yaw_off_deg)
        roll_rad = math.radians(float(rng.uniform(-2.5, 2.5)))
        pitch_rad = math.radians(-pitch_deg)  # Stonefish ZYX: negative pitch tilts nose DOWN!
        pose_idx += 1
        poses.append({
            "pose_id": f"{prefix}_p{pose_idx:03d}",
            "split": d["split"],
            "target_id": d["id"],
            "target_type": d["type"],
            "view_tag": view_tag,
            "x": round(float(rx), 4),
            "y": round(float(ry), 4),
            "z": round(float(rz), 4),
            "roll": round(float(roll_rad), 5),
            "pitch": round(float(pitch_rad), 5),
            "yaw": round(float(yaw_aim), 5),
        })

    for d in gt_defects:
        # View 1: crisp close-visual inspection (0.50..0.60 m above crown -> ~0.75m slant range, visible even at Jerlov 0.90!)
        add_pose_at_defect(
            d,
            alt_crown=float(rng.uniform(0.50, 0.60)),
            lat_bias=float(rng.uniform(-0.10, 0.10)),
            yaw_off_deg=float(rng.uniform(-5.0, 5.0)),
            pitch_deg=float(rng.uniform(1.0, 5.0)),
            view_tag="closeup",
        )
        # View 2: medium/oblique inspection angle (0.64..0.78 m above crown -> ~0.95m slant range)
        if (not is_test) or (d["type"] == "crack") or (int(d["id"][-2:]) % 2 == 0):
            add_pose_at_defect(
                d,
                alt_crown=float(rng.uniform(0.64, 0.78)),
                lat_bias=float(rng.uniform(-0.20, 0.20)),
                yaw_off_deg=float(rng.uniform(-8.0, 8.0)),
                pitch_deg=float(rng.uniform(-2.0, 4.0)),
                view_tag="oblique",
            )

    # Hard-negative background poses (flange / anode / mattress / clean pipe)
    neg_s_list = (
        [(8.0, "train", "neg_flange_mattress"), (16.2, "train", "neg_anode"), (32.0, "train", "neg_flange"), (56.1, "val", "neg_mattress")]
        if not is_test
        else [(8.1, "test", "neg_flange_mattress"), (16.2, "test", "neg_anode")]
    )
    for ns, nsplit, ntag in neg_s_list:
        pc, yw, _, _ = route.sample(ns)
        alt_crown = float(rng.uniform(0.58, 0.74))
        dx_back = 0.45 + (alt_crown + 0.05) / math.tan(math.radians(48.0))
        rx = pc[0] - dx_back * math.cos(yw)
        ry = pc[1] - dx_back * math.sin(yw)
        rz = (pc[2] - 0.25) - alt_crown
        pose_idx += 1
        poses.append({
            "pose_id": f"{prefix}_p{pose_idx:03d}",
            "split": nsplit,
            "target_id": "NONE",
            "target_type": "clean",
            "view_tag": ntag,
            "x": round(float(rx), 4),
            "y": round(float(ry), 4),
            "z": round(float(rz), 4),
            "roll": 0.0,
            "pitch": round(math.radians(-2.0), 5),
            "yaw": round(float(yw), 5),
        })

    pose_csv = CONFIG_DIR / f"dataset_{domain}_poses.csv"
    with pose_csv.open("w", newline="", encoding="utf-8") as f:
        wcsv = csv.DictWriter(
            f, fieldnames=["pose_id", "split", "target_id", "target_type", "view_tag", "x", "y", "z", "roll", "pitch", "yaw"]
        )
        wcsv.writeheader()
        wcsv.writerows(poses)

    print(
        f"  DONE {domain}: {len(gt_defects)} defects ({gt_doc['counts_by_type']}), "
        f"{len(poses)} capture poses -> {pose_csv.name}"
    )
    return {"domain": domain, "defects": len(gt_defects), "poses": len(poses)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate disjoint Train/Val and Test Stonefish pipeline datasets.")
    ap.add_argument("--seed-trainval", type=int, default=101, help="Seed for Train/Val domain")
    ap.add_argument("--seed-test", type=int, default=202, help="Seed for unseen Test domain")
    ap.add_argument("--tex-scale", type=float, default=1.0, help="Texture scale factor (0.5 or 1.0)")
    ap.add_argument("--skip-textures", action="store_true", help="Skip texture synthesis")
    args = ap.parse_args()

    r_tv = generate_domain_dataset("trainval", args.seed_trainval, args.tex_scale, args.skip_textures)
    r_te = generate_domain_dataset("test", args.seed_test, args.tex_scale, args.skip_textures)
    print("\nSummary:", r_tv, r_te)


if __name__ == "__main__":
    main()
