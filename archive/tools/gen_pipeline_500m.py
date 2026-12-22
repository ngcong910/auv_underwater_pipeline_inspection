#!/usr/bin/env python3
"""Procedural generator for a standalone 500 m winding subsea pipeline scenario (`pipeline_500m`).

Generates a reproducible 500.0 m continuous D=0.50 m main pipeline (100 x 5.0 m segments)
winding across a 266 m x 266 m deep-sea bathymetry heightmap without modifying any existing scene:
  - 3 partially buried silt stretches, 3 scoured free-span canyons (exposing 6h underside)
  - Full structural hardware: PLET Start, End Manifold, 3 inline valves, bolted flanges,
    weld collars, sacrificial anodes, concrete saddles, pipe clamps, protection mattresses,
    entangled nets, ship anchors, barnacle clusters, 4 animated gas-leak bubble plumes
  - 80 animated Boids fish across 5 species (reusing existing fish_v2 meshes/textures)
  - 480 unique stratified defects spanning all 8 defect groups / all 24 Table 2B cases (x20 each)
    plus 120 non-defect distractors baked into per-segment 1024x512 albedo + normal atlases
  - Clean spatial train / val / test chainage zones separated by 12-15 m defect-free buffers
    and >= 40 m lateral corridor spacing for zero data leakage during dataset collection

Outputs:
  - mola_auv_sim/data/pipe500/{mesh,texture}/*
  - mola_auv_sim/scenarios/{pipeline_500m,pipeline_500m_white,pipeline_500m_rov,
                            mola_auv_500m,mola_auv_500m_white,mola_auv_500m_rov,
                            pipe500_looks,pipe500_seabed,pipe500_pipeline,pipe500_fish}.scn
  - config/{pipe500_ground_truth.json,pipe500_defects_ground_truth.json,pipe500_waypoints.csv}

Usage:
  python tools/gen_pipeline_500m.py --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from generate_assets import fbm_2d  # noqa: E402
from gen_pipeline_network import PipeBranch, subdivide_polyline  # noqa: E402
from gen_defects import (  # noqa: E402
    SEVERITIES,
    TABLE_2B_CASES,
    ProceduralStampSynthesizer,
    blend_stamp_into_atlas,
    build_pipe_uv1_mesh,
    clock_to_angle_and_v,
    compute_world_pose_on_seg,
)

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
P500_MESH_DIR = DATA_DIR / "pipe500" / "mesh"
P500_TEX_DIR = DATA_DIR / "pipe500" / "texture"
P500_ATLAS_DIR = P500_TEX_DIR / "atlases"
SCENARIOS_DIR = PKG_DIR / "scenarios"
CONFIG_DIR = REPO_ROOT / "config"

PIPE_DIAMETER = 0.50
PIPE_RADIUS = 0.25
SEG_LEN = 5.0

# Spatial zones along the 500 m route (strictly disjoint with 12-15 m buffers)
SPLIT_ZONES = {
    "train": (4.0, 365.0),
    "val": (380.0, 435.0),
    "test": (450.0, 496.0),
}

BURIED_CENTERS_M = (69.0, 231.0, 402.0)
FREESPAN_RANGES_M = ((122.0, 138.0), (286.0, 302.0), (462.0, 476.0))
LEAK_STATIONS_M = (42.0, 185.0, 315.0, 470.0)


def build_500m_topology(seed: int) -> PipeBranch:
    """Build a continuous 500.0 m serpentine main trunk (100 x 5.0 m segments) with >= 42 m leg spacing."""
    rng = np.random.default_rng(seed)
    jit = lambda a=0.06: float(rng.uniform(-a, a))

    # Exact leg lengths: 150 + 60 + 150 + 60 + 80 = 500.0 m (every leg is an integer multiple of 5.0 m)
    spec = [
        # Leg 1: Eastbound (0..150 m)
        (30.0, 0.0, 29.70, "leg1_start"),
        (30.0, 14.0, 29.86 + jit(), "leg1_turn_r"),
        (30.0, -6.0, 29.96 + jit(0.04), "leg1_buried_zone"),       # s=60..90
        (30.0, -12.0, 29.78 + jit(), "leg1_ridge"),
        (30.0, 8.0, 30.04, "leg1_freespan_1"),                     # s=120..150
        # Sweeping U-turn 1 (+Y offset ~48 m, 150..210 m)
        (15.0, 36.0, 29.92, "u1_entry"),
        (15.0, 72.0, 29.78, "u1_mid1"),
        (15.0, 108.0, 29.66, "u1_mid2"),
        (15.0, 144.0, 29.74, "u1_exit"),
        # Leg 2: Westbound (210..360 m)
        (30.0, 178.0, 29.90 + jit(0.04), "leg2_buried_zone"),      # s=210..240
        (30.0, 168.0, 29.72 + jit(), "leg2_slope_up"),
        (30.0, 190.0, 30.08, "leg2_freespan_2"),                   # s=270..300
        (30.0, 182.0, 29.82 + jit(), "leg2_valve_mid"),
        (30.0, 170.0, 29.68 + jit(), "leg2_end_train"),            # s=330..360
        # Sweeping U-turn 2 (+Y offset ~48 m, 360..420 m: buffer -> val)
        (15.0, 144.0, 29.74, "u2_buffer"),                         # s=360..375
        (15.0, 108.0, 29.86, "u2_val_entry"),                      # s=375..390
        (15.0, 72.0, 29.96, "u2_val_buried"),                      # s=390..405
        (15.0, 36.0, 29.80, "u2_val_exit"),                        # s=405..420
        # Leg 3: Eastbound (420..500 m: val tail -> buffer -> test)
        (20.0, 4.0, 29.74, "leg3_val_end"),                        # s=420..440
        (20.0, -10.0, 29.94, "leg3_test_start"),                   # s=440..460
        (20.0, 8.0, 30.06, "leg3_test_freespan"),                  # s=460..480
        (20.0, -4.0, 29.72, "leg3_test_end"),                      # s=480..500
    ]

    pts: List[Tuple[float, float, float, str]] = [(0.0, 0.0, 29.70, "origin")]
    cur = np.array([0.0, 0.0, 29.70], dtype=np.float64)
    for L, y_deg, z_t, tag in spec:
        yr = math.radians(y_deg)
        nxt = np.array([cur[0] + L * math.cos(yr), cur[1] + L * math.sin(yr), z_t], dtype=np.float64)
        pts.append((float(nxt[0]), float(nxt[1]), float(nxt[2]), tag))
        cur = nxt

    main = PipeBranch("main", PIPE_DIAMETER, "PLET_Start")
    main.add_point_sequence(subdivide_polyline(pts, SEG_LEN))
    return main


def generate_500m_heightmap(main: PipeBranch, seed: int) -> Dict:
    """Generate a 512x512 16-bit heightmap covering the full 500 m serpentine route."""
    rng = np.random.default_rng(seed + 13)
    xs = [seg["p_start"][0] for seg in main.segments] + [main.segments[-1]["p_end"][0]]
    ys = [seg["p_start"][1] for seg in main.segments] + [main.segments[-1]["p_end"][1]]
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    span = max(max(xs) - min(xs), max(ys) - min(ys)) + 80.0

    w = h = 512
    scale = round(span / (w - 1), 3)
    full_size = scale * (w - 1)
    gx = np.linspace(cx - full_size * 0.5, cx + full_size * 0.5, w, dtype=np.float32)
    gy = np.linspace(cy - full_size * 0.5, cy + full_size * 0.5, h, dtype=np.float32)
    XX, YY = np.meshgrid(gx, gy)

    min_d2 = np.full((h, w), 1e18, dtype=np.float32)
    near_z = np.full((h, w), 30.0, dtype=np.float32)
    near_s = np.full((h, w), -1.0, dtype=np.float32)

    for seg in main.segments:
        ax, ay, az = seg["p_start"]
        bx, by, bz = seg["p_end"]
        abx, aby = bx - ax, by - ay
        ab2 = abx * abx + aby * aby + 1e-9
        t = np.clip(((XX - ax) * abx + (YY - ay) * aby) / ab2, 0.0, 1.0)
        qx = ax + t * abx
        qy = ay + t * aby
        qz = az + t * (bz - az)
        d2 = (XX - qx) ** 2 + (YY - qy) ** 2
        m = d2 < min_d2
        min_d2 = np.where(m, d2, min_d2)
        near_z = np.where(m, qz, near_z)
        near_s = np.where(m, seg["s_start"] + t * seg["length"], near_s)

    dist = np.sqrt(min_d2)
    z_world = near_z + PIPE_RADIUS + 0.03

    mac_raw = fbm_2d(h, w, rng, (8, 8), octaves=5, tileable=False)
    mac_norm = (mac_raw - mac_raw.min()) / max(float(mac_raw.max() - mac_raw.min()), 1e-6)
    macro = (mac_norm - 0.5) * 3.6
    ripples = 0.08 * np.sin(XX * 0.95 + YY * 0.65 + 2.0 * fbm_2d(h, w, rng, (4, 4), 2, False))
    corridor = np.clip((dist - 1.4) / 5.5, 0.0, 1.0)
    corridor = corridor * corridor * (3.0 - 2.0 * corridor)
    z_world = z_world + corridor * macro + ripples * (0.25 + 0.75 * corridor)

    # 3 partially buried silt stretches
    for bc in BURIED_CENTERS_M:
        env = np.exp(-((near_s - bc) ** 2) / (4.2 ** 2)) * np.exp(-(dist ** 2) / (2.4 ** 2))
        z_world -= 0.36 * env

    # 3 scoured free-span canyons (1.15 m deep trench under pipe)
    for fs0, fs1 in FREESPAN_RANGES_M:
        fc = 0.5 * (fs0 + fs1)
        env = np.exp(-((near_s - fc) ** 2) / (4.8 ** 2)) * np.exp(-(dist ** 2) / (3.8 ** 2))
        z_world += 1.15 * env

    z_world = gaussian_filter(z_world, sigma=1.1)
    z_min = float(np.min(z_world)) - 0.12
    z_max = float(np.max(z_world)) + 0.12
    height_span = z_max - z_min

    norm_u16 = np.clip(1.0 - (z_world - z_min) / height_span, 0.0, 1.0)
    pixels_u16 = np.round(norm_u16 * 65535.0).astype(np.uint16)
    pixels_u16[0, 0] = 0
    pixels_u16[0, 1] = 65535

    P500_TEX_DIR.mkdir(parents=True, exist_ok=True)
    hm_path = P500_TEX_DIR / "pipe500_height16.png"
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

    print(
        f"[PIPE500] Heightmap {w}x{h} covering {full_size:.1f}m x {full_size:.1f}m "
        f"(center=({cx:.1f},{cy:.1f}), relief={z_max - z_min:.2f}m)"
    )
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


def is_in_freespan(s: float) -> bool:
    return any(a <= s <= b for a, b in FREESPAN_RANGES_M)


def allocate_500m_defects(main: PipeBranch, seed: int) -> Tuple[List[Dict], List[Dict]]:
    """Allocate 480 stratified defects (24 cases x 20) + 120 distractors across train/val/test zones."""
    rng = np.random.default_rng(seed + 500)
    per_case = 20  # 24 * 20 = 480 total defects
    # Within each case (20 instances): 15 in train, 2 or 3 in val, 2 or 3 in test -> every case in every split!
    defects: List[Dict] = []
    did = 0

    def seg_at_s(s_query: float) -> Tuple[int, Dict, float]:
        s_c = max(0.2, min(main.total_length - 0.2, s_query))
        for seg in main.segments:
            if seg["s_start"] <= s_c <= seg["s_end"] + 1e-6:
                return int(seg["seg_idx"]), seg, float(s_c - seg["s_start"])
        seg = main.segments[-1]
        return int(seg["seg_idx"]), seg, float(seg["length"] * 0.5)

    for cidx, (ckey, grp, vn_label, subs) in enumerate(TABLE_2B_CASES):
        # 15 train, 2-3 val, 2-3 test (alternating so val=60, test=60, train=360 -> total 480)
        n_val = 3 if (cidx % 2 == 0) else 2
        n_test = 2 if (cidx % 2 == 0) else 3
        n_train = per_case - n_val - n_test  # 15
        split_seq = (["train"] * n_train) + (["val"] * n_val) + (["test"] * n_test)

        for k, sp in enumerate(split_seq):
            did += 1
            sev = SEVERITIES[(k + cidx) % 3]
            sub = subs[k % len(subs)]
            s_lo, s_hi = SPLIT_ZONES[sp]

            # Spread instances evenly with seeded jitter + occasional hotspot clusters
            n_sp = n_train if sp == "train" else (n_val if sp == "val" else n_test)
            k_sp = k if sp == "train" else (k - n_train if sp == "val" else k - n_train - n_val)
            base_frac = (k_sp + 0.5) / max(1, n_sp)
            s_pos = s_lo + base_frac * (s_hi - s_lo) + float(rng.uniform(-3.2, 3.2))
            s_pos = max(s_lo + 0.4, min(s_hi - 0.4, s_pos))

            seg_idx, seg, s_loc = seg_at_s(s_pos)
            s_loc = max(0.32, min(seg["length"] - 0.32, s_loc))
            s_exact = seg["s_start"] + s_loc

            # Clock position: allow 6h underside inside free-span canyons
            if is_in_freespan(s_exact) and (k % 3 == 0):
                clk_hr = 6
            else:
                clk_hr = int([12, 1, 2, 3, 9, 10, 11, 12][(did + cidx) % 8])
            ang_rad, clk_str, v_cyl, theta_top = clock_to_angle_and_v(clk_hr, float(rng.uniform(-9.0, 9.0)))

            L_m = float({"minor": 0.24, "moderate": 0.42, "severe": 0.68}[sev]) * float(rng.uniform(0.85, 1.25))
            W_m = float({"minor": 0.14, "moderate": 0.26, "severe": 0.42}[sev]) * float(rng.uniform(0.85, 1.20))
            if grp == "crack" and "long" in sub:
                L_m = max(L_m, 1.05)

            seg_dict = {
                "p_start": seg["p_start"].tolist(),
                "p_end": seg["p_end"].tolist(),
                "yaw_rad": seg["yaw_rad"],
                "slope_rad": seg["slope_rad"],
                "length": seg["length"],
                "radius": PIPE_RADIUS,
            }
            xyz_ned, nrm_ned = compute_world_pose_on_seg(seg_dict, s_loc, ang_rad, radial_offset=0.0)

            defects.append({
                "defect_id": f"P500_D{did:04d}",
                "split_zone": sp,
                "case_key": ckey,
                "group": grp,
                "type": grp,
                "subtype": sub,
                "vn_label": vn_label,
                "severity": sev,
                "pipe_id": "main",
                "seg_idx": seg_idx,
                "chainage_m": round(float(s_exact), 3),
                "s_local_m": round(float(s_loc), 3),
                "cyl_ang_rad": round(float(ang_rad), 4),
                "cyl_v": round(float(v_cyl), 4),
                "theta_from_top_rad": round(float(theta_top), 4),
                "clock_position": clk_str,
                "length_m": round(L_m, 3),
                "width_m": round(W_m, 3),
                "position_ned": [round(float(v), 4) for v in xyz_ned],
                "normal_ned": [round(float(v), 4) for v in nrm_ned],
                "stamp_seed": int(200000 + did * 197),
            })

    # 120 non-defect distractors (chalk markings, clean welds, light silt streaks, algae wisps)
    distractors: List[Dict] = []
    dist_types = ("clean_weld_seam", "chalk_station_mark", "light_silt_streak", "harmless_algae_wisp")
    for k in range(120):
        s_pos = 3.0 + (k + 0.5) * (494.0 / 120.0) + float(rng.uniform(-1.2, 1.2))
        seg_idx, seg, s_loc = seg_at_s(s_pos)
        s_loc = max(0.35, min(seg["length"] - 0.35, s_loc))
        clk_hr = int([12, 1, 2, 10, 11, 3, 9][k % 7])
        ang_rad, clk_str, v_cyl, _ = clock_to_angle_and_v(clk_hr, float(rng.uniform(-8.0, 8.0)))
        seg_dict = {
            "p_start": seg["p_start"].tolist(),
            "p_end": seg["p_end"].tolist(),
            "yaw_rad": seg["yaw_rad"],
            "slope_rad": seg["slope_rad"],
            "length": seg["length"],
            "radius": PIPE_RADIUS,
        }
        xyz_ned, nrm_ned = compute_world_pose_on_seg(seg_dict, s_loc, ang_rad, radial_offset=0.0)
        distractors.append({
            "distractor_id": f"P500_DIST{k + 1:03d}",
            "type": dist_types[k % len(dist_types)],
            "pipe_id": "main",
            "seg_idx": seg_idx,
            "chainage_m": round(float(seg["s_start"] + s_loc), 3),
            "s_local_m": round(float(s_loc), 3),
            "cyl_v": round(float(v_cyl), 4),
            "clock_position": clk_str,
            "length_m": round(float(rng.uniform(0.20, 0.45)), 3),
            "width_m": round(float(rng.uniform(0.14, 0.32)), 3),
            "position_ned": [round(float(v), 4) for v in xyz_ned],
            "normal_ned": [round(float(v), 4) for v in nrm_ned],
            "stamp_seed": int(500000 + k * 131),
        })

    return defects, distractors


def bake_500m_atlases_and_looks(main: PipeBranch, defects: List[Dict], distractors: List[Dict], seed: int) -> Dict[int, str]:
    """Bake 480 defects + 120 distractors into per-segment 1024x512 albedo + normal PNG atlases."""
    P500_MESH_DIR.mkdir(parents=True, exist_ok=True)
    P500_ATLAS_DIR.mkdir(parents=True, exist_ok=True)

    # Single shared 5.0 m u_repeat=1.0 cylinder mesh for all 100 segments
    build_pipe_uv1_mesh(SEG_LEN, PIPE_RADIUS).write_obj(P500_MESH_DIR / "pipe500_seg_5m.obj")

    base_alb_p = DATA_DIR / "network" / "texture" / "pipe_main_albedo.png"
    base_nrm_p = DATA_DIR / "network" / "texture" / "pipe_main_normal.png"
    base_alb = np.array(
        Image.open(base_alb_p).convert("RGB").resize((1024, 512), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    base_nrm = np.array(
        Image.open(base_nrm_p).convert("RGB").resize((1024, 512), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )

    by_seg_def = defaultdict(list)
    by_seg_dist = defaultdict(list)
    for d in defects:
        by_seg_def[int(d["seg_idx"])].append(d)
    for dt in distractors:
        by_seg_dist[int(dt["seg_idx"])].append(dt)

    synth = ProceduralStampSynthesizer(seed=seed + 500)
    circ = math.pi * PIPE_DIAMETER
    seg_look: Dict[int, str] = {}
    looks_lines = ['<?xml version="1.0"?>\n<scenario>\n    <looks>\n']

    baked = 0
    for seg in main.segments:
        sidx = int(seg["seg_idx"])
        dlist = by_seg_def.get(sidx, [])
        dtlist = by_seg_dist.get(sidx, [])
        if not dlist and not dtlist:
            seg_look[sidx] = "net_pipe_main"
            continue

        alb = base_alb.copy()
        nrm = base_nrm.copy()
        for dt in dtlist:
            lrng = np.random.default_rng(dt["stamp_seed"])
            if dt["type"] == "chalk_station_mark":
                # Bright white/yellow chalk paint mark (non-defect distractor)
                s_rgba = np.zeros((192, 192, 4), dtype=np.uint8)
                s_rgba[70:122, 24:168, :3] = (218, 224, 210)
                s_rgba[70:122, 24:168, 3] = 150
                s_nrm = np.full((192, 192, 3), (128, 128, 255), dtype=np.uint8)
            else:
                grp_proxy = "biofouling" if "algae" in dt["type"] else "coating"
                s_rgba, s_nrm = synth.synthesize(grp_proxy, "light_distractor", "minor", lrng, out_size=256)
                s_rgba[:, :, 3] = (s_rgba[:, :, 3].astype(np.float32) * 0.45).astype(np.uint8)
            blend_stamp_into_atlas(
                alb, nrm, s_rgba, s_nrm,
                dt["s_local_m"] / seg["length"], dt["cyl_v"],
                max(0.05, dt["length_m"] / seg["length"]), max(0.07, dt["width_m"] / circ),
            )

        for d in dlist:
            lrng = np.random.default_rng(d["stamp_seed"])
            s_rgba, s_nrm = synth.synthesize(d["group"], d["subtype"], d["severity"], lrng, out_size=384)
            blend_stamp_into_atlas(
                alb, nrm, s_rgba, s_nrm,
                d["s_local_m"] / seg["length"], d["cyl_v"],
                max(0.06, d["length_m"] / seg["length"]), max(0.08, d["width_m"] / circ),
            )

        lname = f"p500_seg_{sidx:03d}"
        Image.fromarray(np.clip(alb, 0, 255).astype(np.uint8), "RGB").save(
            P500_ATLAS_DIR / f"{lname}_alb.png", compress_level=1
        )
        Image.fromarray(np.clip(nrm, 0, 255).astype(np.uint8), "RGB").save(
            P500_ATLAS_DIR / f"{lname}_nrm.png", compress_level=1
        )
        looks_lines.append(
            f'        <look name="{lname}" gray="1.0" roughness="0.54" metalness="0.22" '
            f'texture="pipe500/texture/atlases/{lname}_alb.png" '
            f'normal_map="pipe500/texture/atlases/{lname}_nrm.png"/>\n'
        )
        seg_look[sidx] = lname
        baked += 1

    looks_lines.append("    </looks>\n</scenario>\n")
    (SCENARIOS_DIR / "pipe500_looks.scn").write_text("".join(looks_lines), encoding="utf-8")
    print(f"[PIPE500] Baked {len(defects)} defects + {len(distractors)} distractors into {baked} 1024x512 atlases")
    return seg_look


def write_pipe500_pipeline_scn(main: PipeBranch, seg_look: Dict[int, str]) -> None:
    """Write pipe500_pipeline.scn with 100 NetPipe_main_XXX segments + full subsea hardware."""
    lines = ['<?xml version="1.0"?>\n<scenario>\n']

    def add_static(name: str, mesh: str, mat: str, look: str, pos: Sequence[float], rpy: Sequence[float], convex: bool = True) -> None:
        cx = "true" if convex else "false"
        lines.append(
            f"""    <static name="{name}" type="model">
        <physical><mesh filename="{mesh}" scale="1.0" convex="{cx}"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="{mesh}" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="{mat}"/><look name="{look}"/>
        <world_transform xyz="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" rpy="{rpy[0]:.5f} {rpy[1]:.5f} {rpy[2]:.5f}"/>
    </static>\n"""
        )

    for seg in main.segments:
        sidx = int(seg["seg_idx"])
        # Name prefix "NetPipe_main_" ensures ClassifyEntityName() maps all 100 segments -> class_id 1 (pipe)
        add_static(
            f"NetPipe_main_{sidx:03d}",
            "pipe500/mesh/pipe500_seg_5m.obj",
            "Steel",
            seg_look[sidx],
            seg["p_mid"],
            seg["sf_rpy"],
            convex=True,
        )

        p = seg["p_start"]
        rpy = seg["sf_rpy"]
        if sidx > 0 and sidx % 3 == 0:
            add_static(f"NetFlange_main_{sidx:03d}", "network/mesh/flange_d50.obj", "Steel", "pipe_flange", p, rpy)
        elif sidx > 0:
            add_static(f"NetWeld_main_{sidx:03d}", "network/mesh/weld_d50.obj", "Steel", "net_steel_forged", p, rpy)

        if sidx % 4 == 2:
            add_static(f"NetAnode_main_{sidx:03d}", "network/mesh/anode_d50.obj", "Steel", "pipe_anode", seg["p_mid"], rpy)

        if sidx % 5 == 1 and not is_in_freespan(seg["s_start"] + 2.5):
            add_static(f"NetSaddle_main_{sidx:03d}", "network/mesh/saddle_d50.obj", "Concrete", "concrete_mattress", seg["p_mid"], rpy)
        if sidx % 6 == 3:
            add_static(f"NetClamp_main_{sidx:03d}", "network/mesh/clamp_d50.obj", "Steel", "net_steel_forged", seg["p_mid"], rpy)

    # 3 inline subsea valves + 2 entangled fishing nets + 2 ship anchors + 4 barnacle clusters
    for idx, s_v in enumerate((165.0, 340.0, 452.0), 1):
        pv, yv, slv, _ = main.sample(s_v)
        add_static(f"NetValve_main_{idx:02d}", "network/mesh/valve_d50.obj", "Steel", "industrial_yellow", pv, (0.0, -slv, yv), convex=False)

    for idx, s_n in enumerate((95.0, 265.0), 1):
        pn, yn, sln, _ = main.sample(s_n)
        add_static(f"NetHazard_FishingNet_{idx:02d}", "network/mesh/fishing_net_tangle.obj", "Neutral", "net_rope_green", pn, (0.0, -sln, yn))

    for idx, s_a in enumerate((155.0, 325.0), 1):
        pa, ya, sla, _ = main.sample(s_a)
        add_static(f"NetHazard_Anchor_{idx:02d}", "network/mesh/ship_anchor.obj", "Steel", "net_steel_forged", (pa[0], pa[1], pa[2] + 0.05), (0.0, -sla, ya + 0.4), convex=False)

    for idx, s_b in enumerate((52.0, 198.0, 355.0, 425.0), 1):
        pb, yb, slb, _ = main.sample(s_b)
        add_static(f"NetHazard_Barnacles_{idx:02d}", "network/mesh/barnacles_d50.obj", "Rock", "net_barnacles", pb, (0.0, -slb, yb))

    lines.append("</scenario>\n")
    (SCENARIOS_DIR / "pipe500_pipeline.scn").write_text("".join(lines), encoding="utf-8")


def write_pipe500_seabed_scn(main: PipeBranch, hm: Dict, seed: int) -> None:
    """Write pipe500_seabed.scn with heightmap, PLET/Manifold, mattresses, burial mounds, and props."""
    rng = np.random.default_rng(seed + 77)
    sample_z = hm["sample_z"]
    lines = ['<?xml version="1.0"?>\n<scenario>\n']
    lines.append(
        f"""    <static name="Pipe500Seabed" type="terrain">
        <height_map filename="pipe500/texture/pipe500_height16.png"/>
        <dimensions scalex="{hm['scale']:.4f}" scaley="{hm['scale']:.4f}" height="{hm['height_span']:.4f}"/>
        <material name="Silt"/>
        <look name="seabed_deep" uv_scale="0.16"/>
        <world_transform xyz="{hm['cx']:.3f} {hm['cy']:.3f} {hm['origin_z']:.4f}" rpy="0.0 0.0 0.0"/>
    </static>\n"""
    )

    # PLET Start + Green Beacon
    p0 = main.segments[0]["p_start"]
    y0 = main.segments[0]["yaw_rad"]
    z0 = sample_z(float(p0[0]), float(p0[1]))
    lines.append(
        f"""    <static name="Net_PLET_Start" type="model">
        <physical><mesh filename="network/mesh/plet_manifold.obj" scale="1.0" convex="false"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="network/mesh/plet_manifold.obj" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Steel"/><look name="industrial_yellow"/>
        <world_transform xyz="{p0[0] - 1.2 * math.cos(y0):.4f} {p0[1] - 1.2 * math.sin(y0):.4f} {z0 + 0.03:.4f}" rpy="0.0 0.0 {y0:.5f}"/>
    </static>
    <light name="Beacon_PLET_Green">
        <specs radius="0.07" illuminance="180.0"/>
        <color rgb="0.15 1.0 0.35"/>
        <world_transform xyz="{p0[0]:.4f} {p0[1] + 0.9:.4f} {z0 - 1.9:.4f}" rpy="0 0 0"/>
    </light>\n"""
    )

    # End Manifold + Red Beacon
    pe = main.segments[-1]["p_end"]
    ye = main.segments[-1]["yaw_rad"]
    ze = sample_z(float(pe[0]), float(pe[1]))
    lines.append(
        f"""    <static name="Net_Manifold_End" type="model">
        <physical><mesh filename="network/mesh/end_manifold.obj" scale="1.0" convex="false"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="network/mesh/end_manifold.obj" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Steel"/><look name="industrial_yellow"/>
        <world_transform xyz="{pe[0] + 1.3 * math.cos(ye):.4f} {pe[1] + 1.3 * math.sin(ye):.4f} {ze + 0.03:.4f}" rpy="0.0 0.0 {ye:.5f}"/>
    </static>
    <light name="Beacon_End_Red">
        <specs radius="0.08" illuminance="210.0"/>
        <color rgb="1.0 0.18 0.12"/>
        <world_transform xyz="{pe[0] + 1.8 * math.cos(ye):.4f} {pe[1] + 1.8 * math.sin(ye):.4f} {ze - 2.9:.4f}" rpy="0 0 0"/>
    </light>\n"""
    )

    # 14 Concrete protection mattresses along the 500 m line
    prop_idx = 0
    for s_m in (18.0, 48.0, 88.0, 112.0, 148.0, 192.0, 222.0, 262.0, 312.0, 348.0, 388.0, 422.0, 456.0, 488.0):
        pm, ym, slm, _ = main.sample(s_m)
        prop_idx += 1
        lines.append(
            f"""    <static name="NetMattress_{prop_idx:02d}" type="model">
        <physical><mesh filename="network/mesh/mattress.obj" scale="1.0" convex="true"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="network/mesh/mattress.obj" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Concrete"/><look name="concrete_mattress"/>
        <world_transform xyz="{pm[0]:.4f} {pm[1]:.4f} {pm[2] + 0.25:.4f}" rpy="0.0 {-slm:.5f} {ym:.5f}"/>
    </static>\n"""
        )

    # Silt burial mounds flanking the 3 buried zones
    for bi, bc in enumerate(BURIED_CENTERS_M):
        for off_s in (-3.5, 0.0, 3.5):
            pb, yb, _, _ = main.sample(bc + off_s)
            for sgn in (-1.0, 1.0):
                wx = pb[0] - sgn * 0.85 * math.sin(yb)
                wy = pb[1] + sgn * 0.85 * math.cos(yb)
                prop_idx += 1
                lines.append(
                    f"""    <static name="NetBurialMound_{bi}_{prop_idx:03d}" type="model">
        <physical><mesh filename="network/mesh/mud_mound.obj" scale="0.72" convex="true"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="network/mesh/mud_mound.obj" scale="0.72"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Silt"/><look name="mud_dark"/>
        <world_transform xyz="{wx:.4f} {wy:.4f} {pb[2] + 0.16:.4f}" rpy="0 0 {yb:.4f}"/>
    </static>\n"""
                )

    def near_pipe(x: float, y: float) -> float:
        d2m = 1e18
        for seg in main.segments:
            ax, ay = seg["p_start"][0], seg["p_start"][1]
            bx, by = seg["p_end"][0], seg["p_end"][1]
            abx, aby = bx - ax, by - ay
            t = max(0.0, min(1.0, ((x - ax) * abx + (y - ay) * aby) / (abx * abx + aby * aby + 1e-9)))
            d2m = min(d2m, (x - (ax + t * abx)) ** 2 + (y - (ay + t * aby)) ** 2)
        return math.sqrt(d2m)

    def place_prop(name: str, mesh: str, mat: str, look: str, dmin: float, dmax: float, srng: Tuple[float, float], zsink: float = 0.08) -> None:
        nonlocal prop_idx
        for _ in range(35):
            sq = float(rng.uniform(3.0, main.total_length - 3.0))
            pc, yc, _, _ = main.sample(sq)
            off = float(rng.uniform(dmin, dmax)) * (1.0 if rng.random() > 0.5 else -1.0)
            wx = float(pc[0] - off * math.sin(yc))
            wy = float(pc[1] + off * math.cos(yc))
            if near_pipe(wx, wy) >= dmin * 0.9:
                wz = sample_z(wx, wy) + zsink
                sc = float(rng.uniform(*srng))
                r0, r1, r2 = float(rng.uniform(-0.15, 0.15)), float(rng.uniform(-0.15, 0.15)), float(rng.uniform(-3.14, 3.14))
                prop_idx += 1
                lines.append(
                    f"""    <static name="{name}_{prop_idx:03d}" type="model">
        <physical><mesh filename="{mesh}" scale="{sc:.2f}" convex="true"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="{mesh}" scale="{sc:.2f}"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="{mat}"/><look name="{look}"/>
        <world_transform xyz="{wx:.3f} {wy:.3f} {wz:.3f}" rpy="{r0:.3f} {r1:.3f} {r2:.3f}"/>
    </static>\n"""
                )
                return

    for i in range(95):
        place_prop("P500Rock", f"network/mesh/boulder_{i % 3}.obj", "Rock", "rock_basalt", 2.8, 16.0, (0.55, 1.65), 0.12)
    for i in range(30):
        place_prop("P500Mud", "network/mesh/mud_mound.obj", "Silt", "mud_dark", 3.0, 14.0, (0.7, 1.35), 0.04)
    for i in range(44):
        place_prop("P500Kelp", "network/mesh/kelp_cluster.obj", "Silt", "kelp_fronds", 2.6, 12.0, (0.65, 1.25), 0.02)
    for i in range(38):
        cm = ("corals/mesh/brain.obj", "corals/mesh/tubolar.obj", "corals/mesh/tree.obj")[i % 3]
        cl = ("NetCoral1", "NetCoral2", "NetCoralTree")[i % 3]
        place_prop("P500Coral", cm, "Rock", cl, 2.8, 14.0, (1.2, 2.0), 0.04)
    for i in range(8):
        place_prop("P500Debris_Drum", "network/mesh/oil_drum.obj", "Steel", "net_spall_rebar", 2.9, 10.0, (0.95, 1.05), -0.22)
    for i in range(8):
        place_prop("P500Debris_Tire", "network/mesh/rubber_tire.obj", "Neutral", "net_rubber_dark", 2.7, 10.0, (0.85, 1.15), -0.10)
    for i in range(5):
        place_prop("P500Debris_Basket", "network/mesh/tool_basket.obj", "Steel", "industrial_yellow", 3.1, 10.0, (0.95, 1.05), 0.0)

    lines.append("</scenario>\n")
    (SCENARIOS_DIR / "pipe500_seabed.scn").write_text("".join(lines), encoding="utf-8")


def write_pipe500_fish_scn(main: PipeBranch, seed: int) -> None:
    """Write pipe500_fish.scn with 80 Boids fish (5 species) + 4 animated gas-leak bubble plumes."""
    rng = np.random.default_rng(seed + 404)
    lines = ['<?xml version="1.0"?>\n<scenario>\n']

    # 4 gas-leak bubble plumes along the 500 m line
    for bi, s_lk in enumerate(LEAK_STATIONS_M):
        pl, _, _, _ = main.sample(s_lk)
        lx, ly, lz = float(pl[0]), float(pl[1]), float(pl[2]) - 0.25
        for sub in range(2):
            kps = []
            for k in range(7):
                f = k / 6.0
                kps.append(
                    f'            <keypoint time="{f * 4.5:.2f}" '
                    f'xyz="{lx + 0.1 * math.sin(k + sub):.3f} {ly + 0.1 * math.cos(k + sub):.3f} {lz - 4.2 * f:.3f}" '
                    f'rpy="0 0 {k:.2f}"/>\n'
                )
            lines.append(
                f"""    <animated name="NetBubble_{bi:02d}_{sub}" type="model" collisions="false">
        <physical><mesh filename="fish/mesh/proxy_box.obj" scale="0.18"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="network/mesh/bubble_plume.obj" scale="0.8"/><origin xyz="0 0 {sub * 0.8:.2f}" rpy="0 0 0"/></visual>
        <material name="Neutral"/><look name="gas_bubble"/>
        <trajectory type="pwl" playback="repeat">
{''.join(kps)}        </trajectory>
    </animated>\n"""
            )

    # 80 Boids fish distributed along the 500 m corridor (reusing existing fish_v2 assets)
    roster = [
        ("anchovy", 40, "fish_v2/mesh/anchovy_lod0.obj", "fish_anchovy"),
        ("snapper", 20, "fish_v2/mesh/snapper_lod0.obj", "fish_snapper"),
        ("grouper", 4, "fish_v2/mesh/grouper_lod0.obj", "fish_grouper"),
        ("flounder", 8, "fish_v2/mesh/flounder_lod0.obj", "fish_flounder"),
        ("jellyfish", 8, "fish_v2/mesh/jellyfish_lod0.obj", "fish_jellyfish"),
    ]
    for sp_name, cnt, mesh_rel, look_name in roster:
        for i in range(cnt):
            sq = float(rng.uniform(5.0, main.total_length - 5.0))
            pf, yf, _, _ = main.sample(sq)
            off = float(rng.uniform(-5.5, 5.5))
            wx = float(pf[0] - off * math.sin(yf))
            wy = float(pf[1] + off * math.cos(yf))
            wz = float(pf[2] - (0.05 if sp_name == "flounder" else rng.uniform(0.6, 2.8)))
            lines.append(
                f"""    <animated name="NetFish_{sp_name}_{i:03d}" type="model" collisions="false">
        <physical><mesh filename="fish/mesh/proxy_box.obj" scale="0.18"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="{mesh_rel}" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Neutral"/><look name="{look_name}"/>
        <trajectory type="manual"/>
        <world_transform xyz="{wx:.3f} {wy:.3f} {wz:.3f}" rpy="0.0 0.0 {yf:.3f}"/>
    </animated>\n"""
            )

    lines.append("</scenario>\n")
    (SCENARIOS_DIR / "pipe500_fish.scn").write_text("".join(lines), encoding="utf-8")


def write_500m_robots_and_masters(main: PipeBranch) -> None:
    """Write robot variants (white default, rov, mola) and master pipeline_500m*.scn files."""
    p0 = main.segments[0]["p_start"]
    y0 = main.segments[0]["yaw_rad"]
    sx = float(p0[0] + 0.8 * math.cos(y0))
    sy = float(p0[1] + 0.8 * math.sin(y0))
    sz = float(p0[2] - 1.15)
    wt_new = f'<world_transform rpy="0.0 0.0 {y0:.5f}" xyz="{sx:.4f} {sy:.4f} {sz:.4f}"/>'

    for suffix, src_name in (
        ("", "mola_auv_network.scn"),
        ("_white", "mola_auv_network_white.scn"),
        ("_rov", "mola_auv_network_rov.scn"),
    ):
        src_p = SCENARIOS_DIR / src_name
        if not src_p.exists():
            continue
        txt = src_p.read_text(encoding="utf-8")
        txt = re.sub(r"<world_transform[^>]+/>", wt_new, txt, count=1)
        (SCENARIOS_DIR / f"mola_auv_500m{suffix}.scn").write_text(txt, encoding="utf-8")

    # 2 gas-leak jet plumes at stations 0 & 2
    pl0, _, _, _ = main.sample(LEAK_STATIONS_M[0])
    pl2, _, _, _ = main.sample(LEAK_STATIONS_M[2])

    for suffix, robot_scn in (
        ("", "mola_auv_500m.scn"),
        ("_white", "mola_auv_500m_white.scn"),
        ("_rov", "mola_auv_500m_rov.scn"),
    ):
        master = f"""<?xml version="1.0"?>
<scenario>
    <!-- Standalone 500 m Winding Subsea Pipeline Scenario (100 x 5 m segments, 480 stratified defects) -->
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
                <center xyz="{pl0[0]:.3f} {pl0[1]:.3f} {pl0[2]:.3f}"/>
                <outlet radius="0.35"/>
                <velocity xyz="0.0 0.0 -0.35"/>
            </current>
            <current type="jet">
                <center xyz="{pl2[0]:.3f} {pl2[1]:.3f} {pl2[2]:.3f}"/>
                <outlet radius="0.35"/>
                <velocity xyz="0.0 0.0 -0.32"/>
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
    <include file="$(find mola_auv_sim)/scenarios/pipe500_looks.scn"/>

    <include file="$(find mola_auv_sim)/scenarios/pipe500_seabed.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/pipe500_pipeline.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/pipe500_fish.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/{robot_scn}"/>
</scenario>
"""
        (SCENARIOS_DIR / f"pipeline_500m{suffix}.scn").write_text(master, encoding="utf-8")


def export_ground_truth_and_waypoints(main: PipeBranch, defects: List[Dict], distractors: List[Dict], seed: int) -> None:
    """Export pipe500_ground_truth.json, pipe500_defects_ground_truth.json, and pipe500_waypoints.csv."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    segs_json = []
    for seg in main.segments:
        segs_json.append({
            "pipe_id": "main",
            "seg_idx": int(seg["seg_idx"]),
            "tag": seg["tag"],
            "s_start": round(float(seg["s_start"]), 4),
            "s_end": round(float(seg["s_end"]), 4),
            "length": round(float(seg["length"]), 4),
            "diameter": PIPE_DIAMETER,
            "radius": PIPE_RADIUS,
            "p_start": [round(float(v), 4) for v in seg["p_start"]],
            "p_end": [round(float(v), 4) for v in seg["p_end"]],
            "p_mid": [round(float(v), 4) for v in seg["p_mid"]],
            "yaw_rad": round(float(seg["yaw_rad"]), 5),
            "slope_rad": round(float(seg["slope_rad"]), 5),
        })

    gt = {
        "seed": seed,
        "total_length_m": round(float(main.total_length), 3),
        "split_zones_m": SPLIT_ZONES,
        "buried_centers_m": list(BURIED_CENTERS_M),
        "freespan_ranges_m": [list(r) for r in FREESPAN_RANGES_M],
        "leak_stations_m": list(LEAK_STATIONS_M),
        "pipes": {
            "main": {
                "pipe_id": "main",
                "diameter_m": PIPE_DIAMETER,
                "total_length_m": round(float(main.total_length), 3),
                "segments": segs_json,
            }
        },
    }
    (CONFIG_DIR / "pipe500_ground_truth.json").write_text(json.dumps(gt, indent=2), encoding="utf-8")

    def_gt = {
        "seed": seed,
        "total_defects": len(defects),
        "total_distractors": len(distractors),
        "split_zones_m": SPLIT_ZONES,
        "defects": defects,
        "distractors": distractors,
    }
    (CONFIG_DIR / "pipe500_defects_ground_truth.json").write_text(json.dumps(def_gt, indent=2), encoding="utf-8")

    # Export 2.0 m sampled tour waypoints for autonomous inspection & HUD progress tracking
    wp_path = CONFIG_DIR / "pipe500_waypoints.csv"
    with wp_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["s_m", "x", "y", "z", "yaw_rad", "tag"])
        s = 0.0
        while s <= main.total_length + 1e-6:
            p, yaw, _, seg = main.sample(min(s, main.total_length))
            w.writerow([f"{s:.2f}", f"{p[0]:.4f}", f"{p[1]:.4f}", f"{p[2]:.4f}", f"{yaw:.5f}", seg["tag"]])
            s += 2.0

    # Summary check
    by_sp = defaultdict(int)
    by_grp = defaultdict(int)
    for d in defects:
        by_sp[d["split_zone"]] += 1
        by_grp[d["group"]] += 1
    print(f"[PIPE500] Total length: {main.total_length:.2f} m ({len(main.segments)} segments x {SEG_LEN:.1f} m)")
    print(f"[PIPE500] Defects by split: {dict(by_sp)} | by group: {dict(by_grp)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate standalone 500 m subsea pipeline scenario + 480 defects")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    main_pipe = build_500m_topology(args.seed)
    hm = generate_500m_heightmap(main_pipe, args.seed)
    defects, distractors = allocate_500m_defects(main_pipe, args.seed)
    seg_look = bake_500m_atlases_and_looks(main_pipe, defects, distractors, args.seed)
    write_pipe500_pipeline_scn(main_pipe, seg_look)
    write_pipe500_seabed_scn(main_pipe, hm, args.seed)
    write_pipe500_fish_scn(main_pipe, args.seed)
    write_500m_robots_and_masters(main_pipe)
    export_ground_truth_and_waypoints(main_pipe, defects, distractors, args.seed)
    print("=== PIPELINE 500M GENERATION COMPLETE ===")


if __name__ == "__main__":
    main()
