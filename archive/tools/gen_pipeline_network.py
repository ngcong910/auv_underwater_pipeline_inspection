#!/usr/bin/env python3
"""Procedural generator for Stage 1 multi-branch subsea pipeline network (Stonefish 1.6).

Generates a reproducible >= 260 m branched subsea pipeline network (NED frame):
  - Main trunk pipe (D = 0.50 m, 160 m, 8 smooth direction turns)
  - T-junction branch (D = 0.30 m, ~66 m) with 3D Tee fitting + grade-separated overpass crossing
  - Y-junction branch (D = 0.30 m, ~60 m) with 3D Wye fitting + 24 m parallel section at 1.20 m spacing
  - Structural hardware: 12-bolt flanges every ~12 m, weld collars every 4 m, concrete saddles,
    pipe clamps, sacrificial zinc anodes, subsea valves, PLET, Manifold, spalled rebar concrete sleeves
  - Terrain & operational hazards: partially buried section, scoured free-span, entangled fishing
    net/rope, heavy ship anchor + chain resting across pipe, heavy barnacle + kelp biofouling
  - Bathymetry 16-bit heightmap (240 m x 200 m, +/-1.5 m natural relief), basalt rocks/reefs,
    corals, drums, tires, net heaps

Outputs:
  - mola_auv_sim/scenarios/{pipeline_network,network_looks,network_seabed,network_pipeline,
                            network_fish,mola_auv_network}.scn
  - mola_auv_sim/data/network/{mesh,texture}/*
  - config/network_ground_truth.json & config/network_waypoints.csv

Usage:
  python tools/gen_pipeline_network.py --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from generate_assets import MeshBuilder, fbm_2d, height_to_normal, save_rgb  # noqa: E402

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
NET_MESH_DIR = DATA_DIR / "network" / "mesh"
NET_TEX_DIR = DATA_DIR / "network" / "texture"
SCENARIOS_DIR = PKG_DIR / "scenarios"
CONFIG_DIR = REPO_ROOT / "config"


# ---------------------------------------------------------------------------
# Polyline / Segment Geometry Helpers
# ---------------------------------------------------------------------------
def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def direction_vec(yaw: float, slope: float) -> np.ndarray:
    """Unit direction in NED (+Z down, +slope tilts downward)."""
    return np.array(
        [math.cos(slope) * math.cos(yaw), math.cos(slope) * math.sin(yaw), math.sin(slope)],
        dtype=np.float64,
    )


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class PipeBranch:
    """Piecewise linear 3D pipeline branch divided into ~4m inspection segments."""

    def __init__(self, pipe_id: str, diameter: float, parent_node: str = "start") -> None:
        self.pipe_id = pipe_id
        self.diameter = diameter
        self.radius = 0.5 * diameter
        self.parent_node = parent_node
        self.segments: List[Dict] = []
        self.total_length = 0.0

    def add_point_sequence(self, points: List[Tuple[np.ndarray, str]]) -> None:
        """Build segments from consecutive 3D anchor points [(pos, tag), ...]."""
        s = 0.0
        for i in range(len(points) - 1):
            p0 = np.array(points[i][0], dtype=np.float64)
            p1 = np.array(points[i + 1][0], dtype=np.float64)
            tag = points[i + 1][1]
            diff = p1 - p0
            length = float(np.linalg.norm(diff))
            if length < 1e-4:
                continue
            d = diff / length
            yaw = math.atan2(d[1], d[0])
            horiz = math.hypot(d[0], d[1])
            slope = math.atan2(d[2], max(horiz, 1e-9))
            self.segments.append(
                {
                    "pipe_id": self.pipe_id,
                    "seg_idx": len(self.segments),
                    "tag": tag,
                    "s_start": s,
                    "s_end": s + length,
                    "length": length,
                    "diameter": self.diameter,
                    "radius": self.radius,
                    "p_start": p0.copy(),
                    "p_end": p1.copy(),
                    "p_mid": 0.5 * (p0 + p1),
                    "dir": d.copy(),
                    "yaw_rad": yaw,
                    "slope_rad": slope,
                    # Stonefish ZYX euler for local +X aligned along d: pitch = -slope
                    "sf_rpy": (0.0, -slope, yaw),
                }
            )
            s += length
        self.total_length = s

    def sample(self, s_query: float) -> Tuple[np.ndarray, float, float, Dict]:
        s_clamped = max(0.0, min(self.total_length - 1e-6, s_query))
        for seg in self.segments:
            if seg["s_start"] <= s_clamped <= seg["s_end"] + 1e-6:
                u = (s_clamped - seg["s_start"]) / seg["length"]
                pos = seg["p_start"] + u * (seg["p_end"] - seg["p_start"])
                return pos, seg["yaw_rad"], seg["slope_rad"], seg
        seg = self.segments[-1]
        return seg["p_end"].copy(), seg["yaw_rad"], seg["slope_rad"], seg


def subdivide_polyline(
    ctrl_pts: List[Tuple[float, float, float, str]], seg_len: float = 4.0
) -> List[Tuple[np.ndarray, str]]:
    """Resample piecewise control nodes into ~4 m straight segments preserving exact control vertices."""
    out: List[Tuple[np.ndarray, str]] = [(np.array(ctrl_pts[0][:3], dtype=np.float64), ctrl_pts[0][3])]
    for i in range(len(ctrl_pts) - 1):
        p0 = np.array(ctrl_pts[i][:3], dtype=np.float64)
        p1 = np.array(ctrl_pts[i + 1][:3], dtype=np.float64)
        tag = ctrl_pts[i + 1][3]
        dist = float(np.linalg.norm(p1 - p0))
        n = max(1, int(round(dist / seg_len)))
        for k in range(1, n + 1):
            t = k / n
            out.append((p0 + t * (p1 - p0), tag))
    return out


def build_network_topology(seed: int, route_csv: Optional[Path] = None) -> Dict:
    """Build main (160m, D=0.5m), branch_t (D=0.3m, T + overpass), branch_y (D=0.3m, Y + parallel)."""
    rng = np.random.default_rng(seed)
    base_z = 30.0
    dz_jit = lambda amp=0.14: float(rng.uniform(-amp, amp))

    if route_csv is not None and route_csv.exists():
        # Stage 5B.5 external route ingestion support (--route-csv)
        raw_pts: List[Tuple[float, float, float, str]] = []
        with route_csv.open("r", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            for row in rd:
                if "x" in row and "y" in row:
                    x = float(row["x"])
                    y = float(row["y"])
                    z = float(row.get("z", base_z - 0.3))
                elif "lat" in row and "lon" in row:
                    lat0 = float(row["lat"])
                    lon0 = float(row["lon"])
                    if not raw_pts:
                        route_lat0, route_lon0 = lat0, lon0
                    x = (lat0 - route_lat0) * 111132.0
                    y = (lon0 - route_lon0) * 111132.0 * math.cos(math.radians(route_lat0))
                    z = float(row.get("depth", row.get("z", base_z - 0.3)))
                else:
                    continue
                raw_pts.append((x, y, z, row.get("tag", "imported_route")))
        if len(raw_pts) >= 2:
            main = PipeBranch("main", 0.50, "PLET_Start")
            main.add_point_sequence(subdivide_polyline(raw_pts, 4.0))
            return _attach_branches_onto_main(main, base_z, rng)

    # Smooth piecewise main trunk: 160.0 m with 8 bends + seeded mild variation
    yaw_j = float(rng.uniform(-3.0, 3.0))
    main_spec = [
        # (len_m, yaw_deg, z_target, tag)
        (12.0,  0.0 + yaw_j,          29.70, "main_start"),
        (16.0, 18.0 + yaw_j,          29.78 + dz_jit(0.08), "turn1_right"),
        (20.0,  0.0,                  29.75, "tee_junction_zone"),   # s=28..48 -> Tee at s=38.0 (straight!)
        (16.0, 22.0 + dz_jit(3.0),    29.92 + dz_jit(0.06), "buried_zone"),          # s=48..64 -> turn 3 + buried
        (20.0,  0.0,                  30.05, "crossing_main_zone"),  # s=64..84 -> Overpass crossing at s=74.0!
        (16.0, -22.0 + dz_jit(3.0),   29.96, "freespan_zone"),        # s=84..100 -> turn 5 + free-span scour
        (36.0,  0.0,                  29.88, "y_and_parallel_zone"), # s=100..136 -> Y-jct at s=104, parallel 108..132
        (12.0, 18.0 + dz_jit(4.0),    29.76 + dz_jit(0.08), "turn7_right_bio"),      # s=136..148 -> biofouling + turn 7
        (12.0, -8.0 + dz_jit(3.0),    29.72, "main_end_approach"),   # s=148..160 -> turn 8 + End Manifold
    ]
    pts_m: List[Tuple[float, float, float, str]] = [(2.0, 0.0, 29.70, "main_origin")]
    cur = np.array([2.0, 0.0, 29.70], dtype=np.float64)
    for L, y_deg, z_t, tag in main_spec:
        y_rad = math.radians(y_deg)
        dx = L * math.cos(y_rad)
        dy = L * math.sin(y_rad)
        nxt = np.array([cur[0] + dx, cur[1] + dy, z_t], dtype=np.float64)
        pts_m.append((float(nxt[0]), float(nxt[1]), float(nxt[2]), tag))
        cur = nxt

    main = PipeBranch("main", 0.50, "PLET_Start")
    main.add_point_sequence(subdivide_polyline(pts_m, 4.0))
    return _attach_branches_onto_main(main, base_z, rng)


def _attach_branches_onto_main(main: PipeBranch, base_z: float, rng: np.random.Generator) -> Dict:
    """Attach T-junction (with overpass crossing over main) and Y-junction (with 1.2m parallel run)."""
    # Exact geometric stations on main
    s_tee = min(38.0, main.total_length * 0.24)
    s_cross = min(74.0, main.total_length * 0.46)
    s_wye = min(104.0, main.total_length * 0.65)
    s_par_start = s_wye + 4.0
    s_par_end = s_par_start + 24.0

    p_tee, yaw_tee, _, _ = main.sample(s_tee)
    p_cross, yaw_cross, _, _ = main.sample(s_cross)
    p_wye, yaw_wye, _, _ = main.sample(s_wye)

    # Forward & Port (-90 deg = -Y when yaw=0) & Starboard (+90 deg = +Y when yaw=0)
    u_tee = np.array([math.cos(yaw_tee), math.sin(yaw_tee), 0.0])
    port_tee = np.array([math.sin(yaw_tee), -math.cos(yaw_tee), 0.0])

    # ---- Branch T (D=0.30m): exits Port (-Y), runs 14m, sweeps East past crossing, crosses OVER main at s_cross!
    bt_raw: List[Tuple[float, float, float, str]] = [
        (float(p_tee[0]), float(p_tee[1]), float(p_tee[2]), "bt_tee_root"),
    ]
    p_bt1 = p_tee + port_tee * 12.0
    bt_raw.append((float(p_bt1[0]), float(p_bt1[1]), float(p_tee[2]), "bt_leg_out"))

    # Intermediate bend toward crossing North-side approach (port of p_cross at 7.0 m, already climbing to Z_over!)
    u_cross = np.array([math.cos(yaw_cross), math.sin(yaw_cross), 0.0])
    port_cross = np.array([math.sin(yaw_cross), -math.cos(yaw_cross), 0.0])
    z_over = float(p_cross[2]) - 1.00  # 1.00 m centerline separation -> ~0.60 m clear gap!

    # Waypoint halfway along Eastbound loop (offset 14 m to port of corridor)
    p_bt_mid = 0.5 * (p_tee + p_cross) + port_cross * 14.5
    bt_raw.append((float(p_bt_mid[0]), float(p_bt_mid[1]), float(p_tee[2]) - 0.15, "bt_east_loop"))

    # Approach on port side of crossing (x = p_cross - 7.5 * port_cross, climbing to z_over)
    p_bt_app = p_cross + port_cross * 8.0
    bt_raw.append((float(p_bt_app[0]), float(p_bt_app[1]), z_over + 0.12, "bt_crossing_climb"))

    # Overpass bridge span directly perpendicular OVER main (from +4m port to -4m starboard -> +4m to -4m along port_cross)
    p_ov0 = p_cross + port_cross * 4.0
    p_ov1 = p_cross - port_cross * 4.0
    bt_raw.append((float(p_ov0[0]), float(p_ov0[1]), z_over, "bt_overpass_entry"))
    bt_raw.append((float(p_cross[0]), float(p_cross[1]), z_over, "bt_crossing_apex"))
    bt_raw.append((float(p_ov1[0]), float(p_ov1[1]), z_over, "bt_overpass_exit"))

    # Descend cleanly back to seabed and turn to dead-end valve
    p_bt_dn = p_cross - port_cross * 8.5
    bt_raw.append((float(p_bt_dn[0]), float(p_bt_dn[1]), float(p_cross[2]) - 0.15, "bt_crossing_descend"))
    p_bt_end = p_bt_dn + u_cross * 8.0 - port_cross * 4.0
    bt_raw.append((float(p_bt_end[0]), float(p_bt_end[1]), float(p_cross[2]) - 0.15, "bt_valve_end"))

    branch_t = PipeBranch("branch_t", 0.30, "T_Junction_Main")
    branch_t.add_point_sequence(subdivide_polyline(bt_raw, 4.0))

    # ---- Branch Y (D=0.30m): exits Wye at s_wye (+18..42 deg), settles into 24 m parallel run at +1.20 m starboard!
    p_ps, yaw_ps, _, _ = main.sample(s_par_start)
    p_pe, yaw_pe, _, _ = main.sample(s_par_end)
    stb_ps = np.array([-math.sin(yaw_ps), math.cos(yaw_ps), 0.0])
    stb_pe = np.array([-math.sin(yaw_pe), math.cos(yaw_pe), 0.0])

    # Midpoint Wye exit at ~38 deg over first 1.8m then smoothly curve into +1.20 m parallel offset
    u_wye = np.array([math.cos(yaw_wye), math.sin(yaw_wye), 0.0])
    stb_wye = np.array([-math.sin(yaw_wye), math.cos(yaw_wye), 0.0])
    p_wye_elbow = p_wye + u_wye * 1.55 + stb_wye * 1.12
    p_par0 = p_ps + stb_ps * 1.20
    p_par1 = p_pe + stb_pe * 1.20
    # After 24m parallel zone, flare out Starboard (+32 deg) and end at Valve Y
    p_by_flare = p_par1 + np.array([math.cos(yaw_pe + 0.56), math.sin(yaw_pe + 0.56), 0.0]) * 16.0
    p_by_end = p_by_flare + np.array([math.cos(yaw_pe + 0.85), math.sin(yaw_pe + 0.85), 0.0]) * 14.0

    by_raw: List[Tuple[float, float, float, str]] = [
        (float(p_wye[0]), float(p_wye[1]), float(p_wye[2]), "by_wye_root"),
        (float(p_wye_elbow[0]), float(p_wye_elbow[1]), float(p_wye[2]), "by_wye_exit"),
        (float(p_par0[0]), float(p_par0[1]), float(p_ps[2]), "by_parallel_start"),
        (float(p_par1[0]), float(p_par1[1]), float(p_pe[2]), "by_parallel_1p2m"),
        (float(p_by_flare[0]), float(p_by_flare[1]), float(p_pe[2]) - 0.06, "by_flare_out"),
        (float(p_by_end[0]), float(p_by_end[1]), float(p_pe[2]) - 0.10, "by_valve_end"),
    ]
    branch_y = PipeBranch("branch_y", 0.30, "Y_Junction_Main")
    branch_y.add_point_sequence(subdivide_polyline(by_raw, 4.0))

    return {
        "main": main,
        "branch_t": branch_t,
        "branch_y": branch_y,
        "s_tee": s_tee,
        "s_cross": s_cross,
        "z_over": z_over,
        "s_wye": s_wye,
        "s_par_start": s_par_start,
        "s_par_end": s_par_end,
        "p_tee": p_tee,
        "p_cross": p_cross,
        "p_wye": p_wye,
        "yaw_tee": yaw_tee,
        "yaw_cross": yaw_cross,
        "yaw_wye": yaw_wye,
    }


# ---------------------------------------------------------------------------
# Procedural 3D Hardware & Environment Meshes
# ---------------------------------------------------------------------------
def build_tee_junction_mesh() -> MeshBuilder:
    """Forged 3D T-junction fitting: D=0.50m main run + D=0.30m perpendicular Port (-Y) branch."""
    mb = MeshBuilder()
    # Main trunk sleeve (-0.65..+0.65 along X)
    mb.add_cylinder_x(-0.65, 0.65, 0.275, 0.275, n_rad=36, n_ax=2, caps=True)
    # Reinforcement saddle collar
    mb.add_cylinder_x(-0.36, 0.36, 0.305, 0.305, n_rad=36, n_ax=1, caps=True)
    # End bolted flanges on main trunk
    for x in (-0.62, 0.62):
        mb.add_cylinder_x(x - 0.04, x + 0.04, 0.345, 0.345, n_rad=32, n_ax=1, caps=True)
    # Perpendicular branch barrel extending to -Y (Port) constructed via stacked boxes/rings rotated to Y
    n_y = 20
    r_b = 0.168
    rings = []
    for iy, y in enumerate((-0.18, -0.78)):
        ring = []
        for ir in range(n_y + 1):
            ang = 2.0 * math.pi * ir / n_y
            px, pz = r_b * math.cos(ang), r_b * math.sin(ang)
            ring.append(mb.add_vertex((px, y, pz), (ir / n_y, float(iy)), (math.cos(ang), 0.0, math.sin(ang))))
        rings.append(ring)
    for ir in range(n_y):
        mb.add_quad(rings[0][ir], rings[1][ir], rings[1][ir + 1], rings[0][ir + 1])
    # Side outlet flange on Y = -0.75
    f_rings = []
    for iy, y in enumerate((-0.70, -0.80)):
        ring = []
        for ir in range(n_y + 1):
            ang = 2.0 * math.pi * ir / n_y
            px, pz = 0.24 * math.cos(ang), 0.24 * math.sin(ang)
            ring.append(mb.add_vertex((px, y, pz), (ir / n_y, float(iy)), (math.cos(ang), 0.0, math.sin(ang))))
        f_rings.append(ring)
    for ir in range(n_y):
        mb.add_quad(f_rings[0][ir], f_rings[1][ir], f_rings[1][ir + 1], f_rings[0][ir + 1])
    return mb


def build_wye_junction_mesh() -> MeshBuilder:
    """Forged 3D 42-deg Y-junction fitting: D=0.50m main sleeve + oblique +Y/+X branch neck."""
    mb = MeshBuilder()
    mb.add_cylinder_x(-0.60, 0.65, 0.275, 0.275, n_rad=36, n_ax=2, caps=True)
    mb.add_cylinder_x(-0.28, 0.38, 0.305, 0.305, n_rad=36, n_ax=1, caps=True)
    for x in (-0.58, 0.62):
        mb.add_cylinder_x(x - 0.04, x + 0.04, 0.345, 0.345, n_rad=32, n_ax=1, caps=True)

    # Oblique Y branch axis pointing at +38 deg toward +Y
    ang_y = math.radians(38.0)
    u = np.array([math.cos(ang_y), math.sin(ang_y), 0.0])
    v = np.array([-math.sin(ang_y), math.cos(ang_y), 0.0])
    w = np.array([0.0, 0.0, 1.0])
    p0 = np.array([0.0, 0.10, 0.0])
    n_r = 20
    for r, t0, t1 in ((0.168, 0.0, 0.85), (0.235, 0.78, 0.88)):
        rings = []
        for it, t in enumerate((t0, t1)):
            c = p0 + u * t
            ring = []
            for ir in range(n_r + 1):
                a = 2.0 * math.pi * ir / n_r
                nrm = math.cos(a) * v + math.sin(a) * w
                pos = c + r * nrm
                ring.append(mb.add_vertex((float(pos[0]), float(pos[1]), float(pos[2])),
                                          (ir / n_r, float(it)), (float(nrm[0]), float(nrm[1]), float(nrm[2]))))
            rings.append(ring)
        for ir in range(n_r):
            mb.add_quad(rings[0][ir], rings[0][ir + 1], rings[1][ir + 1], rings[1][ir])
    return mb


def build_weld_collar_mesh(r_pipe: float) -> MeshBuilder:
    mb = MeshBuilder()
    mb.add_cylinder_x(-0.045, 0.0, r_pipe + 0.002, r_pipe + 0.014, n_rad=32, n_ax=1, caps=False)
    mb.add_cylinder_x(0.0, 0.045, r_pipe + 0.014, r_pipe + 0.002, n_rad=32, n_ax=1, caps=False)
    return mb


def build_concrete_saddle_mesh(r_pipe: float) -> MeshBuilder:
    mb = MeshBuilder()
    # Wide footing + side haunches hugging lower half of pipe (pipe center at z=0, seabed below +Z)
    w_tot = r_pipe * 4.4
    mb.add_box((0.0, 0.0, r_pipe + 0.24), (0.65, w_tot, 0.42), uv_scale=0.6)
    for sgn in (-1.0, 1.0):
        mb.add_box((0.0, sgn * (r_pipe + 0.20), r_pipe * 0.45), (0.58, 0.34, r_pipe * 1.15), uv_scale=0.6)
    return mb


def build_pipe_clamp_mesh(r_pipe: float) -> MeshBuilder:
    mb = MeshBuilder()
    mb.add_cylinder_x(-0.11, 0.11, r_pipe + 0.032, r_pipe + 0.032, n_rad=32, n_ax=1, caps=True)
    # Bolted ear tabs on top/sides
    for sgn in (-1.0, 1.0):
        mb.add_box((0.0, sgn * (r_pipe + 0.05), -0.02), (0.20, 0.07, 0.10))
    return mb


def build_crossing_pier_mesh(clear_span: float = 3.2, height: float = 1.05) -> MeshBuilder:
    """Pair of twin concrete overpass support piers flanking the lower trunk pipe."""
    mb = MeshBuilder()
    for sgn in (-1.0, 1.0):
        mb.add_box((0.0, sgn * (clear_span * 0.5), 0.5 * height + 0.12), (0.85, 0.72, height + 0.20), uv_scale=0.5)
    # Steel saddle beam under upper pipe (local z = +0.16..+0.26)
    mb.add_box((0.0, 0.0, 0.22), (0.65, clear_span + 0.5, 0.14), uv_scale=0.5)
    return mb


def build_subsea_valve_mesh(r_pipe: float) -> MeshBuilder:
    mb = MeshBuilder()
    mb.add_box((0.0, 0.0, r_pipe + 0.20), (1.3, 1.2, 0.28), uv_scale=0.5)
    mb.add_cylinder_x(-0.45, 0.45, r_pipe + 0.10, r_pipe + 0.10, n_rad=24, n_ax=2, caps=True)
    mb.add_cylinder_z(0.0, 0.0, -(r_pipe + 0.58), 0.0, 0.09, n_rad=16)
    mb.add_cylinder_z(0.0, 0.0, -(r_pipe + 0.68), -(r_pipe + 0.58), 0.26, n_rad=20)
    mb.add_cylinder_x(-0.48, -0.40, r_pipe + 0.15, r_pipe + 0.15, n_rad=24, n_ax=1, caps=True)
    mb.add_cylinder_x(0.40, 0.48, r_pipe + 0.15, r_pipe + 0.15, n_rad=24, n_ax=1, caps=True)
    return mb


def build_spalled_rebar_mesh(r_pipe: float) -> MeshBuilder:
    """Exposed steel rebar mesh cage sleeve simulating broken concrete weight-coating."""
    mb = MeshBuilder()
    mb.add_cylinder_x(-0.85, -0.60, r_pipe + 0.015, r_pipe + 0.042, n_rad=32, n_ax=1, caps=True)
    mb.add_cylinder_x(-0.60, 0.60, r_pipe + 0.012, r_pipe + 0.012, n_rad=32, n_ax=2, caps=True)
    mb.add_cylinder_x(0.60, 0.85, r_pipe + 0.042, r_pipe + 0.015, n_rad=32, n_ax=1, caps=True)
    # Axial protruding rebar rods on top half
    for k in range(7):
        ang = -1.2 + 2.4 * k / 6.0
        ry, rz = (r_pipe + 0.025) * math.sin(ang), -(r_pipe + 0.025) * math.cos(ang)
        mb.add_cylinder_x(-0.62, 0.62, 0.008, 0.008, cy=ry, cz=rz, n_rad=6, n_ax=1, caps=True)
    return mb


def build_fishing_net_tangle_mesh(r_pipe: float) -> MeshBuilder:
    """Criss-crossing entangled trawl net & rope wrap over a pipeline span."""
    mb = MeshBuilder()
    rng = np.random.default_rng(707)
    for k in range(18):
        x0 = -1.4 + 2.8 * (k / 17.0)
        tilt = 0.45 if (k % 2 == 0) else -0.45
        for ir in range(14):
            a0 = -2.1 + 4.2 * (ir / 14.0)
            a1 = -2.1 + 4.2 * ((ir + 1) / 14.0)
            r0 = r_pipe + 0.014 + float(rng.uniform(0.0, 0.018))
            p0 = np.array([x0 + tilt * (a0 * 0.22), r0 * math.sin(a0), -r0 * math.cos(a0)])
            p1 = np.array([x0 + tilt * (a1 * 0.22), r0 * math.sin(a1), -r0 * math.cos(a1)])
            mid = 0.5 * (p0 + p1)
            mb.add_box((float(mid[0]), float(mid[1]), float(mid[2])), (0.016, 0.09, 0.016))
    return mb


def build_ship_anchor_mesh() -> MeshBuilder:
    """Heavy steel Hall-type ship anchor + chain pile resting across a subsea pipeline."""
    mb = MeshBuilder()
    # Shank
    mb.add_box((0.0, 0.0, -0.35), (1.75, 0.12, 0.12))
    # Crown & twin pivoted flukes straddling downward over the pipe
    mb.add_box((-0.78, 0.0, -0.25), (0.32, 0.96, 0.14))
    for sy in (-0.42, 0.42):
        mb.add_box((-0.45, sy, -0.10), (0.72, 0.24, 0.10))
    # Shackle ring & heavy chain links coiled beside pipe
    mb.add_cylinder_z(0.88, 0.0, -0.44, -0.24, 0.15, n_rad=16)
    for k in range(10):
        ang = k * 0.65
        mb.add_box((0.95 + 0.35 * math.cos(ang), 0.45 + 0.35 * math.sin(ang), 0.12), (0.14, 0.08, 0.06))
    return mb


def build_barnacle_cluster_mesh(r_pipe: float) -> MeshBuilder:
    """Dense bumpy calcified barnacle & biofouling encrustation collar around upper pipe arc."""
    mb = MeshBuilder()
    rng = np.random.default_rng(909)
    for _ in range(42):
        ax = float(rng.uniform(-1.35, 1.35))
        ang = float(rng.uniform(-1.45, 1.45))
        rr = float(rng.uniform(0.035, 0.085))
        rh = float(rng.uniform(0.03, 0.07))
        cy = (r_pipe + 0.01) * math.sin(ang)
        cz = -(r_pipe + 0.01) * math.cos(ang)
        mb.add_sphere((ax, cy, cz), rr, rr * 0.95, rh, n_lon=8, n_lat=5)
    return mb


def build_rubber_tire_mesh() -> MeshBuilder:
    """Discarded offshore rubber fender tire debris on seabed."""
    mb = MeshBuilder()
    n_r, n_t = 20, 10
    R_maj, r_min = 0.42, 0.14
    grid = []
    for ir in range(n_r + 1):
        u = 2.0 * math.pi * (ir / n_r)
        cu, su = math.cos(u), math.sin(u)
        row = []
        for it in range(n_t + 1):
            v = 2.0 * math.pi * (it / n_t)
            cv, sv = math.cos(v), math.sin(v)
            rr = R_maj + r_min * cv
            px, py, pz = rr * cu, rr * su, r_min * sv
            nx, ny, nz = cv * cu, cv * su, sv
            row.append(mb.add_vertex((px, py, pz), (ir / n_r, it / n_t), (nx, ny, nz)))
        grid.append(row)
    for ir in range(n_r):
        for it in range(n_t):
            mb.add_quad(grid[ir][it], grid[ir + 1][it], grid[ir + 1][it + 1], grid[ir][it + 1])
    return mb


# ---------------------------------------------------------------------------
# Procedural Textures & 16-bit Bathymetry
# ---------------------------------------------------------------------------
def generate_network_textures(rng: np.random.Generator) -> None:
    print("[NET] Generating high-res PBR textures in data/network/texture/ ...")
    # Yellow polymer / concrete weight coat with faint grime & seams (main + branch)
    h, w = 1024, 2048
    n1 = fbm_2d(h, w, rng, (8, 16), 5, tileable=True)
    n2 = fbm_2d(h, w, rng, (32, 64), 3, tileable=True)
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[..., 0] = 178 + 38 * n1 - 24 * (n2 ** 2)
    base[..., 1] = 162 + 34 * n1 - 22 * (n2 ** 2)
    base[..., 2] = 68 + 20 * n1 - 14 * (n2 ** 2)
    # Dark circumferential field-joint bands at UV x edges
    u_grad = np.linspace(0, 1, w, dtype=np.float32)
    joint = (np.exp(-((u_grad - 0.0) ** 2) / 0.0005) + np.exp(-((u_grad - 1.0) ** 2) / 0.0005))[None, :, None]
    base = base * (1.0 - 0.45 * joint)
    save_rgb(NET_TEX_DIR / "pipe_main_albedo.png", base)
    save_rgb(NET_TEX_DIR / "pipe_main_normal.png", height_to_normal(0.6 * n1 + 0.4 * n2, strength=4.2))

    # Slightly darker coated steel for 0.30 m branch pipes so branches read crisply on camera!
    br = np.zeros((h, w, 3), dtype=np.float32)
    br[..., 0] = 148 + 34 * n1 - 18 * n2
    br[..., 1] = 152 + 32 * n1 - 18 * n2
    br[..., 2] = 92 + 24 * n1 - 12 * n2
    save_rgb(NET_TEX_DIR / "pipe_branch_albedo.png", br)
    save_rgb(NET_TEX_DIR / "pipe_branch_normal.png", height_to_normal(0.55 * n1 + 0.45 * n2, strength=3.8))

    # Forged steel hardware / T&Y fittings / anchor
    st = fbm_2d(512, 512, rng, (8, 8), 4, True)
    steel = np.stack([102 + 44 * st, 106 + 44 * st, 114 + 44 * st], axis=-1)
    save_rgb(NET_TEX_DIR / "steel_forged_albedo.png", steel)
    save_rgb(NET_TEX_DIR / "steel_forged_normal.png", height_to_normal(st, 3.0))

    # Spalled rebar concrete exposed steel texture
    sp = fbm_2d(512, 512, rng, (12, 12), 5, True)
    spall = np.stack([132 + 45 * sp, 78 + 30 * sp, 48 + 20 * sp], axis=-1)
    save_rgb(NET_TEX_DIR / "spall_rebar_albedo.png", spall)
    save_rgb(NET_TEX_DIR / "spall_rebar_normal.png", height_to_normal(sp, 6.0))

    # Fishing net rope & barnacles & dark rubber
    nt = fbm_2d(512, 512, rng, (16, 16), 4, True)
    net_tex = np.stack([64 + 48 * nt, 112 + 52 * nt, 76 + 38 * nt], axis=-1)
    save_rgb(NET_TEX_DIR / "net_rope_albedo.png", net_tex)

    brn = fbm_2d(512, 512, rng, (16, 16), 5, True)
    barnacle = np.stack([145 + 55 * brn, 142 + 48 * brn, 126 + 40 * brn], axis=-1)
    save_rgb(NET_TEX_DIR / "barnacle_albedo.png", barnacle)
    save_rgb(NET_TEX_DIR / "barnacle_normal.png", height_to_normal(brn, 6.5))

    tire = fbm_2d(512, 512, rng, (12, 12), 4, True)
    save_rgb(NET_TEX_DIR / "rubber_dark_albedo.png", np.stack([34 + 22 * tire, 36 + 22 * tire, 40 + 22 * tire], axis=-1))


def build_network_bathymetry(topo: Dict, rng: np.random.Generator) -> Dict:
    """Build 513x513 16-bit PNG seabed heightmap (+/-1.5 m natural relief) matching all 3 pipe branches."""
    w = h = 513
    branches: List[PipeBranch] = [topo["main"], topo["branch_t"], topo["branch_y"]]
    all_pts = np.vstack([
        np.array([seg["p_start"] for br in branches for seg in br.segments]),
        np.array([seg["p_end"] for br in branches for seg in br.segments]),
    ])
    x_min, x_max = float(all_pts[:, 0].min()) - 42.0, float(all_pts[:, 0].max()) + 42.0
    y_min, y_max = float(all_pts[:, 1].min()) - 42.0, float(all_pts[:, 1].max()) + 42.0
    full_size = max(x_max - x_min, y_max - y_min, 220.0)
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    scale = full_size / (w - 1)

    xs = cx + (np.arange(w, dtype=np.float32) * scale - full_size * 0.5)
    ys = cy + (np.arange(h, dtype=np.float32) * scale - full_size * 0.5)
    XX, YY = np.meshgrid(xs, ys)

    # Distance to nearest pipe centerline & nearest pipe surface Z
    min_d2 = np.full((h, w), 1e18, dtype=np.float32)
    near_z = np.full((h, w), 30.0, dtype=np.float32)
    near_r = np.full((h, w), 0.25, dtype=np.float32)
    main_s = np.full((h, w), -1.0, dtype=np.float32)
    main_d2 = np.full((h, w), 1e18, dtype=np.float32)

    for br in branches:
        for seg in br.segments:
            # Skip elevated overpass segments of branch_t from raising seabed terrain under bridge!
            if br.pipe_id == "branch_t" and seg["tag"] in ("bt_overpass_entry", "bt_crossing_apex", "bt_overpass_exit"):
                continue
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
            near_r = np.where(mask, br.radius, near_r)
            if br.pipe_id == "main":
                m_mask = d2 < main_d2
                main_d2 = np.where(m_mask, d2, main_d2)
                main_s = np.where(m_mask, seg["s_start"] + t * seg["length"], main_s)

    dist = np.sqrt(min_d2)
    dist_main = np.sqrt(main_d2)

    # Seabed hugs bottom of pipe along corridors (invert + 0.03 m)
    z_world = near_z + near_r + 0.03

    # Natural geological >= +/-1.5 m undulating bathymetry + sand ripples outside narrow pipe corridor
    mac_raw = fbm_2d(h, w, rng, (7, 7), octaves=5, tileable=False)
    mac_norm = (mac_raw - mac_raw.min()) / max(float(mac_raw.max() - mac_raw.min()), 1e-6)
    macro = (mac_norm - 0.5) * 3.35
    ripples = 0.08 * np.sin(XX * 1.05 + YY * 0.7 + 2.2 * fbm_2d(h, w, rng, (4, 4), 2, False))
    corridor_blend = np.clip((dist - 1.35) / 5.5, 0.0, 1.0)
    corridor_blend = corridor_blend * corridor_blend * (3.0 - 2.0 * corridor_blend)
    z_world = z_world + corridor_blend * macro + ripples * (0.25 + 0.75 * corridor_blend)

    # Feature 1: Partially buried stretch on main s=50..62 m (raises sand ~0.34 m around pipe)
    burial_env = np.exp(-((main_s - 56.0) ** 2) / (3.8 ** 2)) * np.exp(-(dist_main ** 2) / (2.3 ** 2))
    z_world -= 0.36 * burial_env

    # Feature 2: Scoured FREE-SPAN pit on main s=85..97 m (carves 1.08 m deep trench under pipe!)
    scour_env = np.exp(-((main_s - 91.0) ** 2) / (4.2 ** 2)) * np.exp(-(dist_main ** 2) / (3.6 ** 2))
    z_world += 1.08 * scour_env

    z_world = gaussian_filter(z_world, sigma=1.15)
    z_min = float(np.min(z_world)) - 0.12
    z_max = float(np.max(z_world)) + 0.12
    height_span = z_max - z_min

    norm_u16 = np.clip(1.0 - (z_world - z_min) / height_span, 0.0, 1.0)
    pixels_u16 = np.round(norm_u16 * 65535.0).astype(np.uint16)
    pixels_u16[0, 0] = 0
    pixels_u16[0, 1] = 65535

    hm_path = NET_TEX_DIR / "network_height16.png"
    hm_path.parent.mkdir(parents=True, exist_ok=True)
    # Match Stonefish vertical flip in OpenGLContent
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

    relief_m = float(np.max(z_world) - np.min(z_world))
    print(f"[NET] Heightmap {w}x{h} covering {full_size:.1f}m x {full_size:.1f}m, relief={relief_m:.2f}m (+/-{0.5*relief_m:.2f}m)")
    return {
        "cx": cx,
        "cy": cy,
        "origin_z": z_max,
        "scale": scale,
        "height_span": height_span,
        "z_min": z_min,
        "z_max": z_max,
        "relief_m": relief_m,
        "sample_z": sample_z,
    }


def build_clean_mud_mound_mesh() -> MeshBuilder:
    """Smooth dome mud/silt mound without center vertex singularity."""
    mb = MeshBuilder()
    n_r, n_a = 10, 24
    apex = mb.add_vertex((0.0, 0.0, -0.39), (0.5, 0.5), (0.0, 0.0, -1.0))
    rings = []
    for ir in range(1, n_r + 1):
        u = ir / n_r
        r = 1.8 * u
        z = -0.45 * math.exp(-(u * 2.1) ** 2) + 0.06
        ring = []
        for ia in range(n_a + 1):
            ang = 2.0 * math.pi * (ia / n_a)
            wob = 1.0 + 0.12 * math.sin(3 * ang + 0.5) + 0.08 * math.cos(5 * ang)
            px, py = r * wob * math.cos(ang), r * wob * math.sin(ang)
            ring.append(mb.add_vertex((px, py, z), (0.5 + 0.5 * u * math.cos(ang), 0.5 + 0.5 * u * math.sin(ang)),
                                      (0.25 * u * math.cos(ang), 0.25 * u * math.sin(ang), -1.0)))
        rings.append(ring)
    for ia in range(n_a):
        mb.add_tri(apex, rings[0][ia + 1], rings[0][ia])
    for ir in range(len(rings) - 1):
        for ia in range(n_a):
            mb.add_quad(rings[ir][ia], rings[ir + 1][ia], rings[ir + 1][ia + 1], rings[ir][ia + 1])
    return mb


def generate_all_meshes(topo: Dict) -> Dict[str, str]:
    """Generate unique segment cylinder meshes and structural fittings."""
    from generate_assets import (
        build_anode_mesh,
        build_boulder_mesh,
        build_bubble_plume_mesh,
        build_debris_meshes,
        build_end_manifold_mesh,
        build_flange_mesh,
        build_kelp_cluster_mesh,
        build_mattress_mesh,
        build_mud_mound_mesh,
        build_pipe_segment_mesh,
        build_plet_manifold_mesh,
    )

    seg_files: Dict[str, str] = {}
    for br in (topo["main"], topo["branch_t"], topo["branch_y"]):
        for seg in br.segments:
            key = (br.diameter, round(seg["length"], 3))
            if key not in seg_files:
                d_cm = int(round(br.diameter * 100))
                l_tag = f"{key[1]:.3f}".replace(".", "p")
                rel = f"network/mesh/pipe_d{d_cm}_{l_tag}m.obj"
                build_pipe_segment_mesh(seg["length"], br.radius).write_obj(DATA_DIR / rel)
                seg_files[str(key)] = rel

    # Structural hardware (both D=0.50 and D=0.30)
    build_flange_mesh(0.25, 0.34, 0.10).write_obj(NET_MESH_DIR / "flange_d50.obj")
    build_flange_mesh(0.15, 0.22, 0.08).write_obj(NET_MESH_DIR / "flange_d30.obj")
    build_weld_collar_mesh(0.25).write_obj(NET_MESH_DIR / "weld_d50.obj")
    build_weld_collar_mesh(0.15).write_obj(NET_MESH_DIR / "weld_d30.obj")
    build_anode_mesh(0.25).write_obj(NET_MESH_DIR / "anode_d50.obj")
    build_anode_mesh(0.15).write_obj(NET_MESH_DIR / "anode_d30.obj")
    build_concrete_saddle_mesh(0.25).write_obj(NET_MESH_DIR / "saddle_d50.obj")
    build_concrete_saddle_mesh(0.15).write_obj(NET_MESH_DIR / "saddle_d30.obj")
    build_pipe_clamp_mesh(0.25).write_obj(NET_MESH_DIR / "clamp_d50.obj")
    build_pipe_clamp_mesh(0.15).write_obj(NET_MESH_DIR / "clamp_d30.obj")
    build_subsea_valve_mesh(0.25).write_obj(NET_MESH_DIR / "valve_d50.obj")
    build_subsea_valve_mesh(0.15).write_obj(NET_MESH_DIR / "valve_d30.obj")
    build_tee_junction_mesh().write_obj(NET_MESH_DIR / "tee_junction.obj")
    build_wye_junction_mesh().write_obj(NET_MESH_DIR / "wye_junction.obj")
    build_crossing_pier_mesh(3.2, 1.05).write_obj(NET_MESH_DIR / "crossing_pier.obj")
    build_spalled_rebar_mesh(0.25).write_obj(NET_MESH_DIR / "spall_rebar_d50.obj")
    build_fishing_net_tangle_mesh(0.25).write_obj(NET_MESH_DIR / "fishing_net_tangle.obj")
    build_ship_anchor_mesh().write_obj(NET_MESH_DIR / "ship_anchor.obj")
    build_barnacle_cluster_mesh(0.25).write_obj(NET_MESH_DIR / "barnacles_d50.obj")
    build_rubber_tire_mesh().write_obj(NET_MESH_DIR / "rubber_tire.obj")
    build_plet_manifold_mesh().write_obj(NET_MESH_DIR / "plet_manifold.obj")
    build_end_manifold_mesh().write_obj(NET_MESH_DIR / "end_manifold.obj")
    build_mattress_mesh().write_obj(NET_MESH_DIR / "mattress.obj")
    build_clean_mud_mound_mesh().write_obj(NET_MESH_DIR / "mud_mound.obj")
    build_kelp_cluster_mesh().write_obj(NET_MESH_DIR / "kelp_cluster.obj")
    build_bubble_plume_mesh().write_obj(NET_MESH_DIR / "bubble_plume.obj")
    for k in range(3):
        build_boulder_mesh(300 + k).write_obj(NET_MESH_DIR / f"boulder_{k}.obj")
    drum, basket = build_debris_meshes()
    drum.write_obj(NET_MESH_DIR / "oil_drum.obj")
    basket.write_obj(NET_MESH_DIR / "tool_basket.obj")
    return seg_files


# ---------------------------------------------------------------------------
# Scenario XML Writers
# ---------------------------------------------------------------------------
def write_network_looks() -> None:
    xml = """<?xml version="1.0"?>
<scenario>
    <looks>
        <look name="net_pipe_main" gray="1.0" roughness="0.50" metalness="0.22"
              texture="network/texture/pipe_main_albedo.png"
              normal_map="network/texture/pipe_main_normal.png"/>
        <look name="net_pipe_branch" gray="1.0" roughness="0.48" metalness="0.26"
              texture="network/texture/pipe_branch_albedo.png"
              normal_map="network/texture/pipe_branch_normal.png"/>
        <look name="net_steel_forged" gray="1.0" roughness="0.38" metalness="0.82"
              texture="network/texture/steel_forged_albedo.png"
              normal_map="network/texture/steel_forged_normal.png"/>
        <look name="net_spall_rebar" gray="1.0" roughness="0.82" metalness="0.35"
              texture="network/texture/spall_rebar_albedo.png"
              normal_map="network/texture/spall_rebar_normal.png"/>
        <look name="net_rope_green" gray="1.0" roughness="0.88" metalness="0.0"
              texture="network/texture/net_rope_albedo.png"/>
        <look name="net_barnacles" gray="1.0" roughness="0.90" metalness="0.0"
              texture="network/texture/barnacle_albedo.png"
              normal_map="network/texture/barnacle_normal.png"/>
        <look name="net_rubber_dark" gray="1.0" roughness="0.92" metalness="0.02"
              texture="network/texture/rubber_dark_albedo.png"/>
    </looks>
</scenario>
"""
    (SCENARIOS_DIR / "network_looks.scn").write_text(xml, encoding="utf-8")


def write_network_pipeline_scn(topo: Dict, seg_files: Dict[str, str], rng: np.random.Generator) -> Dict:
    """Write network_pipeline.scn with pipes, Tee/Wye fittings, flanges, welds, saddles, valves, hazards."""
    lines = ['<?xml version="1.0"?>\n<scenario>\n']
    static_idx = 0

    def add_static(name: str, mesh: str, mat: str, look: str, pos: Sequence[float], rpy: Sequence[float], convex: bool = True) -> None:
        nonlocal static_idx
        static_idx += 1
        cx = "true" if convex else "false"
        lines.append(
            f"""    <static name="{name}" type="model">
        <physical><mesh filename="{mesh}" scale="1.0" convex="{cx}"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="{mesh}" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="{mat}"/><look name="{look}"/>
        <world_transform xyz="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" rpy="{rpy[0]:.5f} {rpy[1]:.5f} {rpy[2]:.5f}"/>
    </static>\n"""
        )

    # 1. Pipeline segments across all 3 branches
    for br in (topo["main"], topo["branch_t"], topo["branch_y"]):
        look = "net_pipe_main" if br.pipe_id == "main" else "net_pipe_branch"
        for seg in br.segments:
            key = str((br.diameter, round(seg["length"], 3)))
            add_static(
                f"NetPipe_{br.pipe_id}_{seg['seg_idx']:02d}",
                seg_files[key],
                "Steel",
                look,
                seg["p_mid"],
                seg["sf_rpy"],
                convex=True,
            )

        # Weld collars every ~4 m, bolted flanges every 12 m, zinc anodes & saddles & clamps
        r_tag = "d50" if br.diameter > 0.4 else "d30"
        for seg_idx, seg in enumerate(br.segments):
            s = seg["s_start"]
            p = seg["p_start"]
            rpy = seg["sf_rpy"]
            # Skip collision with Tee/Wye bodies
            skip_near_main_jct = (
                br.pipe_id == "main" and (abs(s - topo["s_tee"]) < 1.5 or abs(s - topo["s_wye"]) < 1.5)
            ) or (br.pipe_id != "main" and s < 1.8)
            if skip_near_main_jct:
                continue

            if seg_idx > 0 and seg_idx % 3 == 0:
                add_static(f"NetFlange_{br.pipe_id}_{seg_idx:02d}", f"network/mesh/flange_{r_tag}.obj",
                           "Steel", "pipe_flange", p, rpy, convex=True)
            elif seg_idx > 0:
                add_static(f"NetWeld_{br.pipe_id}_{seg_idx:02d}", f"network/mesh/weld_{r_tag}.obj",
                           "Steel", "net_steel_forged", p, rpy, convex=True)

            if seg_idx % 4 == 2:
                add_static(f"NetAnode_{br.pipe_id}_{seg_idx:02d}", f"network/mesh/anode_{r_tag}.obj",
                           "Steel", "pipe_anode", seg["p_mid"], rpy, convex=True)
            if seg_idx % 3 == 1 and "freespan" not in seg["tag"] and "overpass" not in seg["tag"]:
                add_static(f"NetSaddle_{br.pipe_id}_{seg_idx:02d}", f"network/mesh/saddle_{r_tag}.obj",
                           "Concrete", "concrete_mattress", seg["p_mid"], (0.0, 0.0, rpy[2]), convex=True)
            if seg_idx % 5 == 3:
                pos_c, _, _, _ = br.sample(seg["s_start"] + 1.1)
                add_static(f"NetClamp_{br.pipe_id}_{seg_idx:02d}", f"network/mesh/clamp_{r_tag}.obj",
                           "Steel", "net_steel_forged", pos_c, rpy, convex=True)

    # 2. T-Junction, Y-Junction, Overpass Crossing Piers, Subsea Valves & Spalled Rebar Sections
    add_static("NetJunction_Tee_01", "network/mesh/tee_junction.obj", "Steel", "net_steel_forged",
               topo["p_tee"], (0.0, 0.0, topo["yaw_tee"]), convex=False)
    add_static("NetJunction_Wye_01", "network/mesh/wye_junction.obj", "Steel", "net_steel_forged",
               topo["p_wye"], (0.0, 0.0, topo["yaw_wye"]), convex=False)

    # Overpass piers straddling main at crossing station (local Y = +/-1.6m flanks main perpendicular!)
    p_pier = topo["p_cross"].copy()
    p_pier[2] = topo["z_over"]
    add_static("NetCrossingPiers_01", "network/mesh/crossing_pier.obj", "Concrete", "concrete_mattress",
               p_pier, (0.0, 0.0, topo["yaw_cross"]), convex=False)

    # Midline valves & Branch end valves
    p_mv, y_mv, _, _ = topo["main"].sample(62.0)
    add_static("NetValve_Main_Mid", "network/mesh/valve_d50.obj", "Steel", "industrial_yellow",
               p_mv, (0.0, 0.0, y_mv), convex=False)
    add_static("NetValve_BranchT_End", "network/mesh/valve_d30.obj", "Steel", "industrial_yellow",
               topo["branch_t"].segments[-1]["p_end"], (0.0, 0.0, topo["branch_t"].segments[-1]["yaw_rad"]), convex=False)
    add_static("NetValve_BranchY_End", "network/mesh/valve_d30.obj", "Steel", "industrial_yellow",
               topo["branch_y"].segments[-1]["p_end"], (0.0, 0.0, topo["branch_y"].segments[-1]["yaw_rad"]), convex=False)

    # Spalled concrete weight-coating exposing steel/rebar mesh
    for k, s_sp in enumerate((18.0, 44.0, 122.0, 142.0)):
        p_s, y_s, sl_s, _ = topo["main"].sample(s_sp)
        add_static(f"NetSpallRebar_{k:02d}", "network/mesh/spall_rebar_d50.obj",
                   "Steel", "net_spall_rebar", p_s, (0.0, -sl_s, y_s), convex=True)

    # Entangled fishing net/rope, ship anchor, and heavy barnacles on pipe
    p_net, y_net, sl_net, _ = topo["main"].sample(26.0)
    add_static("NetHazard_FishingNet_01", "network/mesh/fishing_net_tangle.obj",
               "Silt", "net_rope_green", p_net, (0.0, -sl_net, y_net), convex=False)

    p_anc, y_anc, _, _ = topo["main"].sample(82.0)
    add_static("NetHazard_ShipAnchor_01", "network/mesh/ship_anchor.obj",
               "Steel", "net_steel_forged", p_anc, (0.0, 0.0, y_anc + 0.35), convex=False)

    for k, s_barn in enumerate((14.0, 138.0, 144.0)):
        p_b, y_b, sl_b, _ = topo["main"].sample(s_barn)
        add_static(f"NetHazard_Barnacles_{k:02d}", "network/mesh/barnacles_d50.obj",
                   "Rock", "net_barnacles", p_b, (0.0, -sl_b, y_b), convex=True)

    lines.append("</scenario>\n")
    (SCENARIOS_DIR / "network_pipeline.scn").write_text("".join(lines), encoding="utf-8")
    return {"static_count": static_idx}


def write_network_seabed_scn(topo: Dict, bathy: Dict, rng: np.random.Generator) -> Dict:
    lines = ["""<?xml version="1.0"?>
<scenario>
    <looks>
        <look name="NetCoral1" gray="1.0" roughness="0.95" metalness="0.0" texture="corals/texture/corals0.png" normal_map="corals/texture/corals_normal.png"/>
        <look name="NetCoral2" gray="1.0" roughness="0.95" metalness="0.0" texture="corals/texture/corals1.png" normal_map="corals/texture/corals_normal.png"/>
        <look name="NetCoralTree" gray="1.0" roughness="0.95" metalness="0.0" texture="corals/texture/coralsTree.png" normal_map="corals/texture/coralsTree_normal.png"/>
    </looks>
"""]
    lines.append(
        f"""    <static name="NetworkSeabedTerrain" type="terrain">
        <height_map filename="network/texture/network_height16.png"/>
        <dimensions scalex="{bathy['scale']:.6f}" scaley="{bathy['scale']:.6f}" height="{bathy['height_span']:.4f}"/>
        <material name="Silt"/>
        <look name="seabed_deep" uv_scale="24.0"/>
        <world_transform xyz="{bathy['cx']:.4f} {bathy['cy']:.4f} {bathy['origin_z']:.4f}" rpy="0.0 0.0 0.0"/>
    </static>\n"""
    )

    sample_z = bathy["sample_z"]
    # Start PLET & End Manifold + Industrial Beacons
    p0 = topo["main"].segments[0]["p_start"]
    y0 = topo["main"].segments[0]["yaw_rad"]
    z_sb0 = sample_z(float(p0[0]), float(p0[1]))
    lines.append(
        f"""    <static name="Net_PLET_Start" type="model">
        <physical><mesh filename="network/mesh/plet_manifold.obj" scale="1.0" convex="false"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="network/mesh/plet_manifold.obj" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Steel"/><look name="industrial_yellow"/>
        <world_transform xyz="{p0[0] - 1.2*math.cos(y0):.4f} {p0[1] - 1.2*math.sin(y0):.4f} {z_sb0 + 0.03:.4f}" rpy="0.0 0.0 {y0:.5f}"/>
    </static>
    <light name="Net_Beacon_Start_Green">
        <specs radius="0.07" illuminance="180.0"/>
        <color rgb="0.15 1.0 0.35"/>
        <world_transform xyz="{p0[0]:.4f} {p0[1] + 0.9:.4f} {z_sb0 - 1.9:.4f}" rpy="0 0 0"/>
    </light>\n"""
    )

    pend = topo["main"].segments[-1]["p_end"]
    yend = topo["main"].segments[-1]["yaw_rad"]
    z_sbe = sample_z(float(pend[0]), float(pend[1]))
    lines.append(
        f"""    <static name="Net_Manifold_End" type="model">
        <physical><mesh filename="network/mesh/end_manifold.obj" scale="1.0" convex="false"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="network/mesh/end_manifold.obj" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Steel"/><look name="industrial_yellow"/>
        <world_transform xyz="{pend[0] + 1.3*math.cos(yend):.4f} {pend[1] + 1.3*math.sin(yend):.4f} {z_sbe + 0.03:.4f}" rpy="0.0 0.0 {yend:.5f}"/>
    </static>
    <light name="Net_Beacon_End_Red">
        <specs radius="0.08" illuminance="210.0"/>
        <color rgb="1.0 0.18 0.12"/>
        <world_transform xyz="{pend[0] + 1.8*math.cos(yend):.4f} {pend[1] + 1.8*math.sin(yend):.4f} {z_sbe - 2.9:.4f}" rpy="0 0 0"/>
    </light>\n"""
    )

    # Concrete protection mattresses on main & branch
    static_props = 0
    for s_m in (10.0, 22.0, 44.0, 70.0, 118.0, 152.0):
        pm, ym, slm, _ = topo["main"].sample(s_m)
        zm = pm[2] + 0.25
        static_props += 1
        lines.append(
            f"""    <static name="NetMattress_{static_props:02d}" type="model">
        <physical><mesh filename="network/mesh/mattress.obj" scale="1.0" convex="true"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="network/mesh/mattress.obj" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Concrete"/><look name="concrete_mattress"/>
        <world_transform xyz="{pm[0]:.4f} {pm[1]:.4f} {zm:.4f}" rpy="0.0 {-slm:.5f} {ym:.5f}"/>
    </static>\n"""
        )

    # Burial silt mounds flanking s=52..60
    for k, s_bm in enumerate((52.5, 56.0, 59.5)):
        pb, yb, _, _ = topo["main"].sample(s_bm)
        for sgn in (-1.0, 1.0):
            wx = pb[0] - sgn * 0.85 * math.sin(yb)
            wy = pb[1] + sgn * 0.85 * math.cos(yb)
            static_props += 1
            lines.append(
                f"""    <static name="NetBurialMound_{k}_{int(sgn+1)}" type="model">
        <physical><mesh filename="network/mesh/mud_mound.obj" scale="0.72" convex="true"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="network/mesh/mud_mound.obj" scale="0.72"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Silt"/><look name="mud_dark"/>
        <world_transform xyz="{wx:.4f} {wy:.4f} {pb[2] + 0.16:.4f}" rpy="0 0 {yb:.4f}"/>
    </static>\n"""
            )

    # Scattered basalt boulders, reefs, industrial drums, tires, kelp, corals outside 2.4 m AUV clearance corridor
    branches = (topo["main"], topo["branch_t"], topo["branch_y"])

    def near_any_pipe(x: float, y: float) -> float:
        d2min = 1e18
        for br in branches:
            for seg in br.segments:
                ax, ay = seg["p_start"][0], seg["p_start"][1]
                bx, by = seg["p_end"][0], seg["p_end"][1]
                abx, aby = bx - ax, by - ay
                t = max(0.0, min(1.0, ((x - ax) * abx + (y - ay) * aby) / (abx * abx + aby * aby + 1e-9)))
                d2min = min(d2min, (x - (ax + t * abx)) ** 2 + (y - (ay + t * aby)) ** 2)
        return math.sqrt(d2min)

    def place_prop(name: str, mesh: str, mat: str, look: str, min_d: float, max_d: float, scale_rng: Tuple[float, float], z_sink: float = 0.08) -> None:
        nonlocal static_props
        for _ in range(40):
            br = branches[int(rng.integers(0, len(branches)))]
            s_q = float(rng.uniform(2.0, br.total_length - 2.0))
            pc, yc, _, _ = br.sample(s_q)
            off = float(rng.uniform(min_d, max_d)) * (1.0 if rng.random() > 0.5 else -1.0)
            wx = float(pc[0] - off * math.sin(yc))
            wy = float(pc[1] + off * math.cos(yc))
            if near_any_pipe(wx, wy) >= min_d * 0.9:
                wz = sample_z(wx, wy) + z_sink
                sc = float(rng.uniform(*scale_rng))
                rw, rx, ry = float(rng.uniform(-0.15, 0.15)), float(rng.uniform(-0.15, 0.15)), float(rng.uniform(-3.14, 3.14))
                static_props += 1
                lines.append(
                    f"""    <static name="{name}_{static_props:03d}" type="model">
        <physical><mesh filename="{mesh}" scale="{sc:.2f}" convex="true"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="{mesh}" scale="{sc:.2f}"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="{mat}"/><look name="{look}"/>
        <world_transform xyz="{wx:.3f} {wy:.3f} {wz:.3f}" rpy="{rw:.3f} {rx:.3f} {ry:.3f}"/>
    </static>\n"""
                )
                return

    for i in range(52):
        place_prop("NetRock", f"network/mesh/boulder_{i % 3}.obj", "Rock", "rock_basalt", 2.8, 12.0, (0.55, 1.55), 0.12)
    for i in range(18):
        place_prop("NetMud", "network/mesh/mud_mound.obj", "Silt", "mud_dark", 2.9, 10.0, (0.7, 1.3), 0.04)
    for i in range(28):
        place_prop("NetKelp", "network/mesh/kelp_cluster.obj", "Silt", "kelp_fronds", 2.5, 9.0, (0.65, 1.20), 0.02)
    for i in range(24):
        c_m = ("corals/mesh/brain.obj", "corals/mesh/tubolar.obj", "corals/mesh/tree.obj")[i % 3]
        c_l = ("NetCoral1", "NetCoral2", "NetCoralTree")[i % 3]
        place_prop("NetCoral", c_m, "Rock", c_l, 2.7, 10.0, (1.2, 2.0), 0.04)
    for i in range(6):
        place_prop("NetDebris_Drum", "network/mesh/oil_drum.obj", "Steel", "net_spall_rebar", 2.8, 7.5, (0.95, 1.05), -0.22)
    for i in range(6):
        place_prop("NetDebris_Tire", "network/mesh/rubber_tire.obj", "Neutral", "net_rubber_dark", 2.6, 7.0, (0.85, 1.15), -0.10)
    for i in range(4):
        place_prop("NetDebris_Basket", "network/mesh/tool_basket.obj", "Steel", "industrial_yellow", 3.0, 8.0, (0.95, 1.05), 0.0)

    lines.append("</scenario>\n")
    (SCENARIOS_DIR / "network_seabed.scn").write_text("".join(lines), encoding="utf-8")
    return {"seabed_statics": static_props}


def write_network_fish_starter_scn(topo: Dict) -> None:
    """Initial fish & gas plume placeholder for Stage 1 (replaced in Stage 4 by 260+ Boids fish)."""
    p_leak, _, _, _ = topo["main"].sample(26.0)
    lx, ly, lz = float(p_leak[0]), float(p_leak[1]), float(p_leak[2]) - 0.25
    lines = ['<?xml version="1.0"?>\n<scenario>\n']
    for bi in range(4):
        kps = []
        for k in range(7):
            f = k / 6.0
            kps.append(f'            <keypoint time="{f * 5.0:.2f}" xyz="{lx + 0.1*math.sin(k):.3f} {ly + 0.1*math.cos(k):.3f} {lz - 4.5*f:.3f}" rpy="0 0 {k:.2f}"/>\n')
        lines.append(
            f"""    <animated name="NetBubble_{bi:02d}" type="model" collisions="false">
        <physical><mesh filename="fish/mesh/proxy_box.obj" scale="0.2"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="network/mesh/bubble_plume.obj" scale="0.8"/><origin xyz="0 0 {bi * 0.7:.2f}" rpy="0 0 0"/></visual>
        <material name="Neutral"/><look name="gas_bubble"/>
        <trajectory type="pwl" playback="repeat">
{''.join(kps)}        </trajectory>
    </animated>\n"""
        )
    lines.append("</scenario>\n")
    (SCENARIOS_DIR / "network_fish.scn").write_text("".join(lines), encoding="utf-8")


def write_mola_auv_network_scn(topo: Dict) -> None:
    """Write robot definition for pipeline_network (with 3rd grazing spotlight + 3-level lamp banks)."""
    src = (SCENARIOS_DIR / "mola_auv_inspection.scn").read_text(encoding="utf-8")
    p0 = topo["main"].segments[0]["p_start"]
    y0 = topo["main"].segments[0]["yaw_rad"]
    sx, sy, sz = p0[0] + 0.6 * math.cos(y0), p0[1] + 0.6 * math.sin(y0), p0[2] - 1.15
    out = src.replace(
        '<world_transform rpy="0.0 0.0 0.00000" xyz="2.8500 0.0000 28.6200"/>',
        f'<world_transform rpy="0.0 0.0 {y0:.5f}" xyz="{sx:.4f} {sy:.4f} {sz:.4f}"/>',
    )
    extra_lights = """\t\t<light name="Light_Side">
\t\t\t<specs radius="0.12" cone_angle="72.0" illuminance="24000.0"/>
\t\t\t<color temperature="5400.0"/>
\t\t\t<origin xyz="0.08 0.34 0.14" rpy="0.22 0.82 -0.52"/>
\t\t\t<link name="base_link"/>
\t\t</light>
\t\t<light name="Light_L_Lo">
\t\t\t<specs radius="0.14" cone_angle="68.0" illuminance="9000.0"/>
\t\t\t<color temperature="5400.0"/>
\t\t\t<origin xyz="0.14 -0.22 0.18" rpy="0.0 0.9076 0.14"/>
\t\t\t<link name="LightL"/>
\t\t</light>
\t\t<light name="Light_R_Lo">
\t\t\t<specs radius="0.14" cone_angle="68.0" illuminance="9000.0"/>
\t\t\t<color temperature="5400.0"/>
\t\t\t<origin xyz="0.14 0.22 0.18" rpy="0.0 0.9076 -0.14"/>
\t\t\t<link name="LightR"/>
\t\t</light>
\t\t<light name="Light_L_Hi">
\t\t\t<specs radius="0.14" cone_angle="68.0" illuminance="42000.0"/>
\t\t\t<color temperature="5800.0"/>
\t\t\t<origin xyz="0.14 -0.22 0.18" rpy="0.0 0.9076 0.14"/>
\t\t\t<link name="LightL"/>
\t\t</light>
\t\t<light name="Light_R_Hi">
\t\t\t<specs radius="0.14" cone_angle="68.0" illuminance="42000.0"/>
\t\t\t<color temperature="5800.0"/>
\t\t\t<origin xyz="0.14 0.22 0.18" rpy="0.0 0.9076 -0.14"/>
\t\t\t<link name="LightR"/>
\t\t</light>
\t\t<light name="Light_Side_Hi">
\t\t\t<specs radius="0.12" cone_angle="72.0" illuminance="34000.0"/>
\t\t\t<color temperature="5800.0"/>
\t\t\t<origin xyz="0.08 0.34 0.14" rpy="0.22 0.82 -0.52"/>
\t\t\t<link name="base_link"/>
\t\t</light>"""
    out = out.replace(
        '\t\t\t<ros_service topic="/mola_auv/lights/left"/>\n\t\t</light>',
        '\t\t\t<ros_service topic="/mola_auv/lights/left"/>\n\t\t</light>\n' + extra_lights,
    )
    (SCENARIOS_DIR / "mola_auv_network.scn").write_text(out, encoding="utf-8")


def write_master_network_scn(topo: Dict) -> None:
    p_leak1, _, _, _ = topo["main"].sample(26.0)
    p_leak2, _, _, _ = topo["main"].sample(90.0)
    bt_len = topo["branch_t"].total_length
    by_len = topo["branch_y"].total_length
    p_leak3, _, _, _ = topo["branch_t"].sample(min(22.0, bt_len * 0.5))
    p_leak4, _, _, _ = topo["branch_y"].sample(min(20.0, by_len * 0.5))
    xml = f"""<?xml version="1.0"?>
<scenario>
    <environment>
        <ned latitude="41.7777" longitude="3.0333"/>
        <ocean>
            <water density="1031.0" jerlov="0.34"/>
            <waves height="0.0"/>
            <particles enabled="true"/>
            <current type="uniform">
                <velocity xyz="0.04 0.06 0.0"/>
            </current>
            <current type="jet">
                <center xyz="{p_leak1[0]:.3f} {p_leak1[1]:.3f} {p_leak1[2] - 0.25:.3f}"/>
                <outlet radius="0.32"/>
                <velocity xyz="0.0 0.0 -0.42"/>
            </current>
            <current type="jet">
                <center xyz="{p_leak2[0]:.3f} {p_leak2[1]:.3f} {p_leak2[2] - 0.25:.3f}"/>
                <outlet radius="0.30"/>
                <velocity xyz="0.0 0.0 -0.38"/>
            </current>
            <current type="jet">
                <center xyz="{p_leak3[0]:.3f} {p_leak3[1]:.3f} {p_leak3[2] - 0.20:.3f}"/>
                <outlet radius="0.28"/>
                <velocity xyz="0.05 0.0 -0.35"/>
            </current>
            <current type="jet">
                <center xyz="{p_leak4[0]:.3f} {p_leak4[1]:.3f} {p_leak4[2] - 0.20:.3f}"/>
                <outlet radius="0.28"/>
                <velocity xyz="-0.04 0.05 -0.36"/>
            </current>
        </ocean>
        <atmosphere>
            <sun azimuth="35.0" elevation="2.0"/>
        </atmosphere>
    </environment>

    <include file="$(find mola_auv_sim)/scenarios/materials_looks.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/inspection_looks.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/network_looks.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/network_fish_looks.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/network_seabed.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/network_pipeline.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/network_fish.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/mola_auv_network.scn"/>
</scenario>
"""
    (SCENARIOS_DIR / "pipeline_network.scn").write_text(xml, encoding="utf-8")


def export_ground_truth_and_waypoints(topo: Dict, bathy: Dict, seed: int) -> None:
    """Export config/network_ground_truth.json and config/network_waypoints.csv."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    pipes_json = {}
    total_len = 0.0
    for name in ("main", "branch_t", "branch_y"):
        br: PipeBranch = topo[name]
        total_len += br.total_length
        samples = []
        s_vals = list(np.arange(0.0, br.total_length, 1.0)) + [br.total_length]
        for s in s_vals:
            pos, yaw, slope, seg = br.sample(s)
            samples.append(
                {
                    "s_m": round(float(s), 3),
                    "xyz_ned": [round(float(v), 4) for v in pos],
                    "yaw_deg": round(math.degrees(yaw), 2),
                    "slope_deg": round(math.degrees(slope), 2),
                    "tag": seg["tag"],
                }
            )
        segs_meta = [
            {
                "seg_idx": seg["seg_idx"],
                "s_start": round(seg["s_start"], 3),
                "s_end": round(seg["s_end"], 3),
                "length": round(seg["length"], 3),
                "p_start": [round(float(v), 4) for v in seg["p_start"]],
                "p_end": [round(float(v), 4) for v in seg["p_end"]],
                "p_mid": [round(float(v), 4) for v in seg["p_mid"]],
                "yaw_rad": round(seg["yaw_rad"], 5),
                "slope_rad": round(seg["slope_rad"], 5),
                "sf_rpy": [round(float(v), 5) for v in seg["sf_rpy"]],
                "tag": seg["tag"],
            }
            for seg in br.segments
        ]
        pipes_json[name] = {
            "pipe_id": name,
            "diameter_m": br.diameter,
            "length_m": round(br.total_length, 3),
            "parent": br.parent_node,
            "segments": segs_meta,
            "centerline_1m": samples,
        }

    # Network graph topology for Stage 5.2 Chinese Postman planner
    graph_nodes = [
        {"id": "PLET_START", "pipe": "main", "s": 0.0, "xyz": [round(float(v), 3) for v in topo["main"].segments[0]["p_start"]]},
        {"id": "JCT_TEE", "pipe": "main", "s": round(topo["s_tee"], 3), "xyz": [round(float(v), 3) for v in topo["p_tee"]]},
        {"id": "CROSSING_MAIN", "pipe": "main", "s": round(topo["s_cross"], 3), "xyz": [round(float(v), 3) for v in topo["p_cross"]]},
        {"id": "JCT_WYE", "pipe": "main", "s": round(topo["s_wye"], 3), "xyz": [round(float(v), 3) for v in topo["p_wye"]]},
        {"id": "MANIFOLD_END", "pipe": "main", "s": round(topo["main"].total_length, 3), "xyz": [round(float(v), 3) for v in topo["main"].segments[-1]["p_end"]]},
        {"id": "VALVE_BT_END", "pipe": "branch_t", "s": round(topo["branch_t"].total_length, 3), "xyz": [round(float(v), 3) for v in topo["branch_t"].segments[-1]["p_end"]]},
        {"id": "VALVE_BY_END", "pipe": "branch_y", "s": round(topo["branch_y"].total_length, 3), "xyz": [round(float(v), 3) for v in topo["branch_y"].segments[-1]["p_end"]]},
    ]
    graph_edges = [
        {"from": "PLET_START", "to": "JCT_TEE", "pipe": "main", "s0": 0.0, "s1": round(topo["s_tee"], 3), "length_m": round(topo["s_tee"], 3)},
        {"from": "JCT_TEE", "to": "VALVE_BT_END", "pipe": "branch_t", "s0": 0.0, "s1": round(topo["branch_t"].total_length, 3), "length_m": round(topo["branch_t"].total_length, 3)},
        {"from": "JCT_TEE", "to": "JCT_WYE", "pipe": "main", "s0": round(topo["s_tee"], 3), "s1": round(topo["s_wye"], 3), "length_m": round(topo["s_wye"] - topo["s_tee"], 3)},
        {"from": "JCT_WYE", "to": "VALVE_BY_END", "pipe": "branch_y", "s0": 0.0, "s1": round(topo["branch_y"].total_length, 3), "length_m": round(topo["branch_y"].total_length, 3)},
        {"from": "JCT_WYE", "to": "MANIFOLD_END", "pipe": "main", "s0": round(topo["s_wye"], 3), "s1": round(topo["main"].total_length, 3), "length_m": round(topo["main"].total_length - topo["s_wye"], 3)},
    ]

    gt = {
        "seed": seed,
        "coordinate_frame": "NED",
        "total_length_m": round(total_len, 3),
        "bathymetry": {"relief_m": round(bathy["relief_m"], 3), "z_min": round(bathy["z_min"], 3), "z_max": round(bathy["z_max"], 3)},
        "special_features": {
            "t_junction": {"s_main": round(topo["s_tee"], 3), "xyz": [round(float(v), 3) for v in topo["p_tee"]]},
            "y_junction": {"s_main": round(topo["s_wye"], 3), "xyz": [round(float(v), 3) for v in topo["p_wye"]]},
            "parallel_1p2m": {"s_main_start": round(topo["s_par_start"], 3), "s_main_end": round(topo["s_par_end"], 3), "spacing_m": 1.20},
            "overpass_crossing": {"s_main": round(topo["s_cross"], 3), "main_z": round(float(topo["p_cross"][2]), 3), "branch_t_z": round(float(topo["z_over"]), 3)},
            "buried_section_m": [50.0, 62.0],
            "freespan_section_m": [85.0, 97.0],
            "fishing_net_s": 26.0,
            "ship_anchor_s": 82.0,
            "barnacles_s": [14.0, 138.0, 144.0],
        },
        "graph": {"nodes": graph_nodes, "edges": graph_edges},
        "pipes": pipes_json,
    }
    (CONFIG_DIR / "network_ground_truth.json").write_text(json.dumps(gt, indent=2), encoding="utf-8")

    # Export Eulerian/Chinese-Postman coverage tour CSV:
    # main(0->s_tee) -> branch_t(0->end->back to JCT_TEE) -> main(s_tee->s_wye) -> branch_y(0->end->back) -> main(s_wye->end)
    tour_pts: List[Tuple[np.ndarray, float, str]] = []
    def append_span(br: PipeBranch, s0: float, s1: float, tag: str, reverse: bool = False) -> None:
        step = -2.0 if reverse else 2.0
        s_list = list(np.arange(s0, s1, step))
        if not s_list or abs(s_list[-1] - s1) > 0.2:
            s_list.append(s1)
        for s in s_list:
            pos, yaw, _, _ = br.sample(s)
            if reverse:
                yaw = wrap_angle(yaw + math.pi)
            tour_pts.append((pos, yaw, f"{br.pipe_id}:{tag}"))

    append_span(topo["main"], 0.0, topo["s_tee"], "trunk_1")
    append_span(topo["branch_t"], 0.0, topo["branch_t"].total_length, "out")
    append_span(topo["branch_t"], topo["branch_t"].total_length, 0.0, "return", reverse=True)
    append_span(topo["main"], topo["s_tee"], topo["s_wye"], "trunk_2")
    append_span(topo["branch_y"], 0.0, topo["branch_y"].total_length, "out")
    append_span(topo["branch_y"], topo["branch_y"].total_length, 0.0, "return", reverse=True)
    append_span(topo["main"], topo["s_wye"], topo["main"].total_length, "trunk_3")

    with (CONFIG_DIR / "network_waypoints.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["s_m", "x", "y", "z", "yaw_rad", "tag"])
        cum_s = 0.0
        prev_p = tour_pts[0][0]
        for pos, yaw, tag in tour_pts:
            cum_s += float(np.linalg.norm(pos - prev_p))
            wr.writerow([f"{cum_s:.3f}", f"{pos[0]:.4f}", f"{pos[1]:.4f}", f"{pos[2]:.4f}", f"{yaw:.5f}", tag])
            prev_p = pos


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--route-csv", type=Path, default=None, help="Optional external route CSV (NED or lat/lon)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    topo = build_network_topology(args.seed, route_csv=args.route_csv)
    generate_network_textures(rng)
    bathy = build_network_bathymetry(topo, rng)
    seg_files = generate_all_meshes(topo)
    write_network_looks()
    st_meta = write_network_pipeline_scn(topo, seg_files, rng)
    sb_meta = write_network_seabed_scn(topo, bathy, rng)
    write_network_fish_starter_scn(topo)
    write_mola_auv_network_scn(topo)
    write_master_network_scn(topo)
    export_ground_truth_and_waypoints(topo, bathy, args.seed)

    tot = topo["main"].total_length + topo["branch_t"].total_length + topo["branch_y"].total_length
    print(f"[DONE] Pipeline Network generated (seed={args.seed}):")
    print(f"       main={topo['main'].total_length:.2f}m (D=0.50m, 8 bends)")
    print(f"       branch_t={topo['branch_t'].total_length:.2f}m (D=0.30m, T-junction + overpass)")
    print(f"       branch_y={topo['branch_y'].total_length:.2f}m (D=0.30m, Y-junction + 24m @ 1.2m parallel)")
    print(f"       TOTAL={tot:.2f}m | pipeline statics={st_meta['static_count']} | seabed props={sb_meta['seabed_statics']}")


if __name__ == "__main__":
    main()
