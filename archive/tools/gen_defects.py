#!/usr/bin/env python3
"""Procedural generator for Stage 2 & 2B underwater pipeline defect suites.

Generates:
  1. Procedural >= 1024 px RGBA (diffuse + alpha) + tangent-space normal map stamp library:
       45 unique procedural variants per defect group (8 groups x 45 = 360 stamps >= 40/group)
       plus unique per-defect parametric perturbations so no two defects share identical pixels.
  2. Survey network defects (`network`: >= 360 defects covering all 24 Table 2B rows x 15 each,
     stratified 5 minor / 5 moderate / 5 severe, non-uniform hotspot clusters + clean stretches,
     clock angles 12h..11h including 6h on free-span/bridge, plus 120 non-defect distractors).
  3. Dedicated high-density dataset gallery (`defect_gallery.scn`: >= 1,200 defects = 24 rows x 50).
  4. Both unbaked decal benchmark (`--mode decal`, per-entity SegmentationCamera IDs) and
     high-FPS baked per-segment 2048x1024 texture atlases (`--mode atlas`) preserving full GT JSON.
  5. Exports `config/network_defects_ground_truth.json`, `config/gallery_defects_ground_truth.json`,
     and `reports/thong_ke_khuyet_tat.md` (with automatic shortage flagging/top-up check).

Usage:
  python tools/gen_defects.py --seed 42 --count 360 --gallery-count 1200 [--mode atlas|decal]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from generate_assets import MeshBuilder, build_defect_patch_mesh, fbm_2d, height_to_normal, save_rgb  # noqa: E402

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
STAMPS_DIR = DATA_DIR / "defects_v2" / "stamps"
DECAL_TEX_DIR = DATA_DIR / "defects_v2" / "decal_tex"
ATLAS_DIR = DATA_DIR / "network" / "texture" / "atlases"
GAL_ATLAS_DIR = DATA_DIR / "gallery" / "texture"
GAL_MESH_DIR = DATA_DIR / "gallery" / "mesh"
SCENARIOS_DIR = PKG_DIR / "scenarios"
CONFIG_DIR = REPO_ROOT / "config"
REPORTS_DIR = REPO_ROOT / "reports"


# ---------------------------------------------------------------------------
# Complete Table 2B Taxonomy (24 canonical rows spanning all 8 parent groups)
# ---------------------------------------------------------------------------
# Tuple: (case_key, group, vn_label, subtypes_list)
TABLE_2B_CASES: List[Tuple[str, str, str, Tuple[str, ...]]] = [
    # Group 1: Crack (Nứt) — 7 rows
    ("crack_longitudinal", "crack", "Nứt dọc trục ngắn / dài (>1m) / nứt tóc",
     ("longitudinal_short", "longitudinal_long", "hairline")),
    ("crack_circumferential", "crack", "Nứt vòng một phần / kín chu vi",
     ("circ_partial", "circ_full")),
    ("crack_oblique_stepped", "crack", "Nứt xiên 30-60° / nứt bậc thang",
     ("oblique_30_60", "stepped")),
    ("crack_branching_star", "crack", "Nứt chân chim / hình sao / chùm song song",
     ("crows_foot", "star_impact", "parallel_cluster")),
    ("crack_wide_metal", "crack", "Nứt hở rộng thấy kim loại bên trong",
     ("wide_open_metal",)),
    ("crack_weld_flange", "crack", "Nứt mối hàn dọc/vòng, chân mặt bích, lỗ bu-lông",
     ("weld_longitudinal", "weld_circumferential", "flange_toe", "bolt_hole")),
    ("crack_leak_algae", "crack", "Nứt xuyên thành có rò khí / bị rong che một phần",
     ("through_wall_gas_leak", "algae_occluded")),

    # Group 2: Corrosion (Rỉ / ăn mòn) — 5 rows
    ("corr_speckle_pitting", "corrosion", "Rỉ điểm lấm tấm / rỗ sâu đơn & cụm",
     ("rust_speckle", "pitting_single", "pitting_cluster")),
    ("corr_patch_scale", "corrosion", "Rỉ mảng nhỏ / >50% chu vi / vảy bong tróc",
     ("rust_patch_small", "rust_patch_large_50pct", "flaking_scale")),
    ("corr_streak_blister", "corrosion", "Rỉ chảy vệt / rỉ dưới lớp sơn phồng rộp",
     ("weeping_rust_streak", "under_paint_blister")),
    ("corr_weld_flange_galv", "corrosion", "Rỉ quanh mối hàn / mặt bích-bu lông / gần anode",
     ("weld_zone_rust", "flange_bolt_rust", "galvanic_near_anode")),
    ("corr_mic_perf_thin", "corrosion", "Ăn mòn vi sinh đen xanh / thủng lỗ / mỏng thành có mép",
     ("mic_dark_bio", "rust_through_hole", "wall_thinning_step")),

    # Group 3: Wear / Mechanical (Mòn / cơ học) — 3 rows
    ("wear_abrasion_scratch", "wear", "Mòn sáng bóng do cáp-neo cọ / xước dài",
     ("bright_cable_anchor_wear", "long_scratch")),
    ("wear_gouge_dent", "wear", "Rãnh cắt / móp nhẹ / móp sâu",
     ("gouge_groove", "dent_shallow", "dent_deep")),
    ("wear_oval_buckle", "wear", "Bẹp ống oval / cong vênh / lõm kèm nứt",
     ("ovalized_pipe", "buckled_bent", "dent_with_crack")),

    # Group 4: Coating (Lớp phủ) — 2 rows
    ("coating_paint", "coating", "Bong sơn mảng nhỏ-lớn / phồng rộp sơn",
     ("paint_peel_small", "paint_peel_large", "paint_blister")),
    ("coating_concrete_spall", "coating", "Bong bê tông lộ lưới thép / nứt bê tông / mất đoạn bọc",
     ("concrete_spall_rebar", "concrete_crack", "missing_coating_collar")),

    # Group 5: Hardware / Joints (Mối nối / phụ kiện) — 2 rows
    ("hw_flange_gasket", "hardware_joint", "Thiếu bu-lông / bu-lông rỉ / mặt bích lệch-hở / rò gioăng",
     ("missing_bolts", "rusted_bolts", "misaligned_flange", "open_flange_gap", "gasket_leak")),
    ("hw_clamp_saddle_anode", "hardware_joint", "Kẹp ống gãy / gối đỡ sụp / anode mòn 50%-hết-rơi mất",
     ("broken_clamp", "collapsed_saddle", "anode_50pct", "anode_depleted", "anode_missing")),

    # Group 6: Leak (Rò rỉ) — 1 row
    ("leak_plumes_crust", "leak", "Rò bong bóng nhỏ / phun mạnh / dầu loang / cặn rò khô",
     ("gas_bubbles_small", "jet_plume_strong", "oil_slick_plume", "dried_leak_crust")),

    # Group 7: Biofouling / Occlusion (Bám bẩn / che khuất) — 2 rows
    ("bio_barnacles_kelp", "biofouling", "Hà dày che khuyết tật / rong dài",
     ("thick_barnacles_over_defect", "long_kelp_algae")),
    ("bio_mud_net_rope", "biofouling", "Bùn phủ nửa ống / lưới đánh cá quấn / dây thừng cọ",
     ("half_mud_covered", "wrapped_fishing_net", "chafing_rope")),

    # Group 8: Combined (Kết hợp) — 2 rows
    ("combo_crack_rust_dent", "combined", "Nứt+rỉ / móp+nứt / rỉ+bong sơn",
     ("crack_plus_rust", "dent_plus_crack", "rust_plus_peeling")),
    ("combo_weld_leak_edge", "combined", "Nứt mối hàn+rò / mép vùng sáng đèn / cá che một phần",
     ("weld_crack_plus_leak", "spotlight_penumbra_defect", "fish_partially_occluded")),
]

DISTRACTOR_TYPES = ("algae_streak", "shadow_band", "mud_stain", "coating_seam")
SEVERITIES = ("minor", "moderate", "severe")

GROUP_TO_CLASS_ID = {
    "pipe": 0,
    "crack": 1,
    "corrosion": 2,
    "wear": 3,
    "coating": 4,
    "hardware_joint": 5,
    "leak": 6,
    "biofouling": 7,
    "combined": 1,  # primary hazard defaults to crack/combined in YOLO; full group stored in JSON!
}


# ---------------------------------------------------------------------------
# Fast Noise Bank + Procedural RGBA + Normal Map Stamp Synthesizer (>= 1024px)
# ---------------------------------------------------------------------------
class ProceduralStampSynthesizer:
    """Fast procedural generator for unique >= 1024px RGBA & normal defect textures."""

    def __init__(self, seed: int = 42, size: int = 1024) -> None:
        self.size = size
        self.rng = np.random.default_rng(seed)
        print(f"[STAMPS] Building multi-octave noise bank at {size}x{size}...")
        self.noise_bank = [fbm_2d(size, size, self.rng, (8, 8), 4, True) for _ in range(6)]
        self.fine_bank = [fbm_2d(size, size, self.rng, (32, 32), 3, True) for _ in range(4)]

    def _noise_sample(self, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        n0 = self.noise_bank[int(rng.integers(0, len(self.noise_bank)))]
        nf = self.fine_bank[int(rng.integers(0, len(self.fine_bank)))]
        sy, sx = int(rng.integers(0, self.size)), int(rng.integers(0, self.size))
        n = np.roll(np.roll(n0, sy, axis=0), sx, axis=1)
        f = np.roll(np.roll(nf, sx, axis=0), sy, axis=1)
        if rng.random() > 0.5:
            n = n[::-1, :]
        if rng.random() > 0.5:
            f = f[:, ::-1]
        return n, f

    def synthesize(
        self, group: str, subtype: str, severity: str, rng: np.random.Generator, out_size: int = 1024
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (rgba_uint8 [H,W,4], normal_uint8 [H,W,3]) at out_size x out_size."""
        n, f = self._noise_sample(rng)
        sz = self.size
        sev_k = {"minor": 0.65, "moderate": 1.0, "severe": 1.38}[severity]

        # Build alpha + height relief + RGB depending on defect group/subtype
        rgb = np.zeros((sz, sz, 3), dtype=np.float32)
        alpha = np.zeros((sz, sz), dtype=np.float32)
        height = np.full((sz, sz), 0.5, dtype=np.float32)

        def paint_crack(angle_deg: float, width_px: float, n_branches: int, with_rust: bool = False) -> None:
            nonlocal rgb, alpha, height
            mask_img = Image.new("L", (sz, sz), 0)
            draw = ImageDraw.Draw(mask_img)
            cx, cy = sz * 0.5, sz * 0.5
            rad = math.radians(angle_deg)
            dx, dy = math.cos(rad), math.sin(rad)
            span = sz * (0.28 + 0.14 * sev_k)
            if "longitudinal_long" in subtype:
                span = sz * 0.44
            elif "circ_full" in subtype:
                span = sz * 0.47
            elif "hairline" in subtype:
                width_px = max(2.0, width_px * 0.45)

            n_clusters = 3 if "parallel" in subtype else 1
            for ci in range(n_clusters):
                off = (ci - (n_clusters - 1) * 0.5) * sz * 0.085
                ox, oy = cx - dy * off, cy + dx * off
                pts = []
                steps = 22
                for k in range(steps + 1):
                    t = (k / steps - 0.5) * 2.0
                    jig = (rng.uniform(-1, 1) * 0.055 * sz) if k not in (0, steps) else 0.0
                    px = ox + t * span * dx - jig * dy + (0.04 * sz * (ci % 2 == 1) if "stepped" in subtype and k > steps // 2 else 0.0)
                    py = oy + t * span * dy + jig * dx
                    pts.append((px, py))
                w_line = max(2, int(round(width_px * sev_k)))
                draw.line(pts, fill=255, width=w_line)
                for _ in range(n_branches):
                    bp = pts[int(rng.integers(3, max(4, len(pts) - 3)))]
                    bang = rad + float(rng.uniform(-1.35, 1.35))
                    blen = float(rng.uniform(0.08, 0.24)) * sz
                    bpts = [bp]
                    for bk in range(1, 6):
                        bpts.append((
                            bp[0] + (bk / 5.0) * blen * math.cos(bang) + float(rng.uniform(-8, 8)),
                            bp[1] + (bk / 5.0) * blen * math.sin(bang) + float(rng.uniform(-8, 8)),
                        ))
                    draw.line(bpts, fill=235, width=max(2, w_line // 2))

            m = np.array(mask_img, dtype=np.float32) / 255.0
            halo = gaussian_filter(m, sigma=max(4.0, width_px * 1.4))
            core = gaussian_filter(m, sigma=1.2)
            # Cracks: very faint flush chipped concrete collar + dark incised abyssal slot!
            if "wide_open" in subtype:
                steel_vis = np.clip((core - 0.55) * 2.2, 0.0, 1.0)
                col_c = np.stack([24 + 55 * steel_vis + 22 * f, 26 + 60 * steel_vis + 22 * f, 30 + 68 * steel_vis + 22 * f], axis=-1)
            else:
                col_c = np.stack([18 + 20 * f, 19 + 18 * f, 20 + 18 * f], axis=-1)
            halo_col = np.stack([135 - 35 * n + 20 * f, 128 - 40 * n + 18 * f, 75 - 25 * n + 14 * f], axis=-1)
            if with_rust:
                halo_col[..., 0] += 36
                halo_col[..., 1] -= 14
            alpha_l = np.clip(core * 1.1 + halo * 0.65, 0.0, 1.0)
            rgb[:] = halo_col * (1.0 - core[..., None]) + col_c * core[..., None]
            alpha[:] = alpha_l
            height[:] = 0.5 - 0.42 * core + 0.03 * halo * (n - 0.5)

        if group == "crack":
            ang = 0.0
            if "circ" in subtype or "weld_circumferential" in subtype or "flange" in subtype:
                ang = 90.0
            elif "oblique" in subtype:
                ang = float(rng.choice([-45.0, 45.0]) + rng.uniform(-12.0, 12.0))
            elif "crows_foot" in subtype or "star" in subtype:
                ang = float(rng.uniform(-25.0, 25.0))
            nb = 7 if ("crows_foot" in subtype or "star" in subtype) else 3
            wpx = 14.0 if "wide" in subtype else (5.0 if "hairline" in subtype else 9.0)
            paint_crack(ang, wpx, nb, with_rust=("weld" in subtype or "flange" in subtype))
            if "algae" in subtype:
                yy, xx = np.mgrid[0:sz, 0:sz]
                alg = np.clip(1.0 - np.hypot(xx - sz * 0.6, yy - sz * 0.45) / (sz * 0.25), 0.0, 1.0) * (n > 0.45)
                rgb = rgb * (1.0 - alg[..., None]) + np.array([38.0, 82.0, 40.0]) * alg[..., None]
                alpha = np.maximum(alpha, alg * 0.92)

        elif group == "corrosion":
            yy, xx = np.mgrid[0:sz, 0:sz]
            nx_n = (xx - sz * 0.5) / (sz * 0.36)
            ny_n = (yy - sz * 0.5) / (sz * 0.36)
            rad_n = np.hypot(nx_n, ny_n)
            blob = np.clip(1.0 - rad_n + (n - 0.5) * 0.72, 0.0, 1.0)
            if "speckle" in subtype or "pitting" in subtype:
                blob = np.clip((f > (0.64 - 0.08 * sev_k)).astype(np.float32) * (rad_n < 1.15), 0.0, 1.0)
                blob = gaussian_filter(blob, sigma=2.2 if "speckle" in subtype else 4.5)
            elif "streak" in subtype:
                # Weeping vertical/gravity streak down V
                streak = np.exp(-((nx_n * 2.4 + (n - 0.5) * 0.8) ** 2)) * np.clip(1.2 - np.abs(ny_n - 0.1) * 0.95, 0, 1)
                blob = np.clip(streak + 0.35 * (n - 0.4), 0.0, 1.0)
            elif "large" in subtype:
                blob = np.clip(1.18 - rad_n * 0.75 + (n - 0.5) * 0.55, 0.0, 1.0)

            alpha[:] = np.clip(blob * (1.1 + 0.3 * sev_k), 0.0, 1.0)
            if "mic" in subtype:  # Dark blue-black bio-corrosion!
                rgb[..., 0] = 28 + 32 * f + 24 * n
                rgb[..., 1] = 44 + 34 * f + 24 * n
                rgb[..., 2] = 62 + 40 * f + 28 * n
            else:
                # Multi-phase iron oxide: Fe2O3 (bright rust orange) + FeOOH (ochre) + Fe3O4 (dark pit core)
                rgb[..., 0] = 158 + 58 * n - 45 * (1.0 - f) * (alpha > 0.75)
                rgb[..., 1] = 68 + 44 * f - 25 * (n < 0.35)
                rgb[..., 2] = 28 + 24 * f
            height[:] = 0.5 - 0.32 * alpha * (1.0 - f) + 0.08 * (n - 0.5) * alpha

        elif group == "wear":
            yy, xx = np.mgrid[0:sz, 0:sz]
            nx_n = (xx - sz * 0.5) / (sz * 0.38)
            ny_n = (yy - sz * 0.5) / (sz * 0.30)
            ang = float(rng.uniform(-0.6, 0.6))
            rx = nx_n * math.cos(ang) - ny_n * math.sin(ang)
            ry = nx_n * math.sin(ang) + ny_n * math.cos(ang)
            if "scratch" in subtype or "gouge" in subtype:
                band = np.exp(-((ry * (8.0 if "scratch" in subtype else 4.2)) ** 2)) * np.clip(1.1 - np.abs(rx), 0, 1)
                alpha[:] = np.clip(band * (0.9 + 0.4 * f), 0.0, 1.0)
                height[:] = 0.5 - 0.36 * alpha
            else:  # bright wear / dent / oval / buckle
                rad_d = np.hypot(rx * 1.1, ry * 1.4)
                alpha[:] = np.clip((1.0 - rad_d + 0.35 * (n - 0.5)) * (0.85 + 0.25 * sev_k), 0.0, 1.0)
                height[:] = 0.5 - (0.38 if "dent" in subtype or "buckle" in subtype else 0.10) * np.clip(1.0 - rad_d, 0, 1)
            # Bare bright brushed steel interior
            steel_b = 176 + 52 * f + 24 * n
            rgb[..., 0] = steel_b * 0.94
            rgb[..., 1] = steel_b * 0.98
            rgb[..., 2] = np.minimum(255.0, steel_b * 1.06)

        elif group == "coating":
            yy, xx = np.mgrid[0:sz, 0:sz]
            rad_c = np.hypot((xx - sz * 0.5) / (sz * 0.38), (yy - sz * 0.5) / (sz * 0.36))
            patch = np.clip(1.05 - rad_c + (n - 0.48) * 0.85, 0.0, 1.0)
            alpha[:] = np.clip((patch > 0.35).astype(np.float32) * (0.75 + 0.25 * f), 0.0, 1.0)
            alpha[:] = gaussian_filter(alpha, sigma=2.0)
            if "rebar" in subtype or "concrete" in subtype:
                # Rebar grid pattern inside spalled concrete cavity
                grid_rebar = ((np.sin(xx * 0.09) > 0.72) | (np.sin(yy * 0.09) > 0.72)).astype(np.float32)
                rgb[..., 0] = 88 + 45 * f + 42 * grid_rebar
                rgb[..., 1] = 82 + 40 * f + 20 * (1.0 - grid_rebar)
                rgb[..., 2] = 74 + 34 * f
                height[:] = 0.5 - 0.28 * alpha + 0.22 * grid_rebar * alpha
            else:
                # Peeling / blistering paint exposing primer + dark coat under-edge
                rgb[..., 0] = 112 + 45 * n + 20 * f
                rgb[..., 1] = 118 + 42 * n
                rgb[..., 2] = 122 + 38 * n
                height[:] = 0.5 - 0.16 * alpha + 0.10 * ((alpha > 0.2) & (alpha < 0.45))

        elif group == "hardware_joint":
            # Mechanical ring / bolt / anode corrosion / gap visual signature
            yy, xx = np.mgrid[0:sz, 0:sz]
            ny_n = (yy - sz * 0.5) / (sz * 0.35)
            nx_n = (xx - sz * 0.5) / (sz * 0.22)
            band = np.exp(-(nx_n ** 2) * 2.5) * np.clip(1.1 - np.abs(ny_n) * 0.6, 0, 1)
            alpha[:] = np.clip(band * (0.85 + 0.3 * n), 0.0, 1.0)
            rgb[..., 0] = 148 + 45 * n
            rgb[..., 1] = 82 + 35 * f
            rgb[..., 2] = 48 + 28 * f
            height[:] = 0.5 - 0.24 * alpha * (f > 0.5)

        elif group == "leak":
            yy, xx = np.mgrid[0:sz, 0:sz]
            rad_l = np.hypot((xx - sz * 0.5) / (sz * 0.38), (yy - sz * 0.5) / (sz * 0.38))
            plume = np.clip(1.0 - rad_l + (n - 0.45) * 0.75, 0.0, 1.0)
            alpha[:] = np.clip(plume, 0.0, 1.0)
            if "oil" in subtype:  # iridescent dark oil sheen!
                rgb[..., 0] = 42 + 65 * np.sin(n * 12.0) ** 2
                rgb[..., 1] = 38 + 55 * np.cos(n * 10.0) ** 2
                rgb[..., 2] = 68 + 80 * f
            elif "dried" in subtype:  # white-yellow mineral crust residue
                rgb[..., 0] = 205 + 35 * n
                rgb[..., 1] = 198 + 32 * n
                rgb[..., 2] = 152 + 30 * f
            else:  # dark vent orifice + pale bubble halo
                rgb[..., 0] = 52 + 95 * f
                rgb[..., 1] = 74 + 90 * f
                rgb[..., 2] = 82 + 95 * f
            height[:] = 0.5 - 0.25 * (rad_l < 0.28) + 0.14 * (n - 0.5) * alpha

        elif group == "biofouling":
            yy, xx = np.mgrid[0:sz, 0:sz]
            rad_b = np.hypot((xx - sz * 0.5) / (sz * 0.42), (yy - sz * 0.5) / (sz * 0.42))
            alpha[:] = np.clip(1.05 - rad_b + (n - 0.45) * 0.75, 0.0, 1.0)
            if "mud" in subtype:
                rgb[..., 0] = 88 + 30 * n
                rgb[..., 1] = 78 + 28 * n
                rgb[..., 2] = 54 + 22 * f
            elif "barnacle" in subtype:
                bumps = (np.sin(xx * 0.08 + n * 5.0) * np.sin(yy * 0.08 + f * 5.0)) > 0.25
                rgb[..., 0] = 162 + 52 * bumps + 22 * f
                rgb[..., 1] = 156 + 48 * bumps + 20 * f
                rgb[..., 2] = 136 + 38 * bumps + 18 * f
                height[:] = 0.5 + 0.34 * bumps * alpha
            else:  # kelp / algae / net / rope
                rgb[..., 0] = 44 + 34 * n
                rgb[..., 1] = 92 + 52 * f
                rgb[..., 2] = 46 + 26 * n
                height[:] = 0.5 + 0.20 * (n - 0.5) * alpha

        elif group == "combined":
            paint_crack(float(rng.uniform(-35, 35)), 11.0, 5, with_rust=True)
            # Overlay heavy rust / peeling patch over part of crack
            yy, xx = np.mgrid[0:sz, 0:sz]
            rust_m = np.clip(0.95 - np.hypot((xx - sz * 0.45) / (sz * 0.35), (yy - sz * 0.52) / (sz * 0.35)) + (n - 0.5) * 0.7, 0.0, 1.0)
            rust_col = np.stack([168 + 45 * n, 72 + 32 * f, 30 + 20 * f], axis=-1)
            rgb = rgb * (1.0 - 0.55 * rust_m[..., None]) + rust_col * (0.55 * rust_m[..., None])
            alpha[:] = np.clip(np.maximum(alpha, rust_m * 0.88), 0.0, 1.0)

        norm_u8 = height_to_normal(height, strength=4.8)
        rgba_u8 = np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), np.clip(alpha * 255.0, 0, 255).astype(np.uint8)])

        if out_size != sz:
            rgba_u8 = np.array(Image.fromarray(rgba_u8, "RGBA").resize((out_size, out_size), Image.Resampling.BILINEAR))
            norm_u8 = np.array(Image.fromarray(norm_u8, "RGB").resize((out_size, out_size), Image.Resampling.BILINEAR))
        return rgba_u8, norm_u8

    def synthesize_distractor(self, dtype: str, rng: np.random.Generator, out_size: int = 512) -> Tuple[np.ndarray, np.ndarray]:
        n, f = self._noise_sample(rng)
        sz = self.size
        yy, xx = np.mgrid[0:sz, 0:sz]
        rad = np.hypot((xx - sz * 0.5) / (sz * 0.40), (yy - sz * 0.5) / (sz * 0.40))
        alpha = np.clip(1.0 - rad + (n - 0.5) * 0.7, 0.0, 1.0) * 0.78
        rgb = np.zeros((sz, sz, 3), dtype=np.float32)
        if dtype == "algae_streak":
            rgb[..., 0], rgb[..., 1], rgb[..., 2] = 68 + 24 * f, 108 + 30 * n, 52 + 18 * f
        elif dtype == "shadow_band":
            alpha = np.exp(-(((xx - sz * 0.5) / (sz * 0.14)) ** 2)) * 0.52 * np.clip(1.1 - np.abs(yy - sz * 0.5) / (sz * 0.45), 0, 1)
            rgb[..., 0], rgb[..., 1], rgb[..., 2] = 58, 56, 32
        elif dtype == "mud_stain":
            rgb[..., 0], rgb[..., 1], rgb[..., 2] = 104 + 28 * n, 94 + 24 * n, 64 + 18 * n
        else:  # coating_seam
            alpha = np.exp(-(((xx - sz * 0.5) / (sz * 0.035)) ** 2)) * 0.65
            rgb[..., 0], rgb[..., 1], rgb[..., 2] = 110 + 18 * f, 104 + 18 * f, 48 + 12 * f
        rgba = np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), np.clip(alpha * 255.0, 0, 255).astype(np.uint8)])
        norm = height_to_normal(0.5 + 0.04 * (n - 0.5) * alpha, strength=1.8)
        if out_size != sz:
            rgba = np.array(Image.fromarray(rgba, "RGBA").resize((out_size, out_size), Image.Resampling.BILINEAR))
            norm = np.array(Image.fromarray(norm, "RGB").resize((out_size, out_size), Image.Resampling.BILINEAR))
        return rgba, norm


# ---------------------------------------------------------------------------
# UV-Exact Segment Mesh & Atlas Baking Helpers
# ---------------------------------------------------------------------------
def build_pipe_uv1_mesh(length: float, radius: float) -> MeshBuilder:
    """Cylinder along X [-L/2, +L/2] with non-tiled u in [0,1] for 1:1 defect atlas baking."""
    mb = MeshBuilder()
    mb.add_cylinder_x(-length * 0.5, length * 0.5, radius, radius, n_rad=44, n_ax=8, caps=True, u_repeat=1.0, v_repeat=1.0)
    return mb


def clock_to_angle_and_v(clock_hour: int, jitter_deg: float = 0.0) -> Tuple[float, str, float, float]:
    """Convert clock face hour (12=top -Z, 3=stbd +Y, 6=bot +Z, 9=port -Y) to Stonefish cyl v in [0,1]."""
    # Recall generate_assets cylinder: y = r*cos(ang), z = r*sin(ang), ang = 2*pi*v
    # So:
    #   12h (top: y=0, z=-r) -> ang = 270 deg (v = 0.75)
    #    3h (stbd: y=+r, z=0) -> ang = 0 deg  (v = 0.00)
    #    6h (bot: y=0, z=+r) -> ang = 90 deg  (v = 0.25)
    #    9h (port: y=-r, z=0) -> ang = 180 deg (v = 0.50)
    ang_deg = (clock_hour * 30.0 - 90.0 + jitter_deg) % 360.0
    if ang_deg > 180.0:
        ang_deg_signed = ang_deg - 360.0
    else:
        ang_deg_signed = ang_deg
    ang_rad = math.radians(ang_deg)
    v_cyl = ang_deg / 360.0
    # theta_top_deg: 0 = 12h (top), +90 = 3h (stbd), 180/-180 = 6h, -90 = 9h (port)
    theta_from_top_rad = math.radians((clock_hour % 12) * 30.0 + jitter_deg)
    return ang_rad, f"{clock_hour if clock_hour != 0 else 12}h", v_cyl, theta_from_top_rad


def compute_world_pose_on_seg(seg: Dict, s_local: float, ang_rad: float, radial_offset: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact 3D NED point and unit outward normal on cylinder surface."""
    p0 = np.array(seg["p_start"], dtype=np.float64)
    p1 = np.array(seg["p_end"], dtype=np.float64)
    yaw = float(seg["yaw_rad"])
    slope = float(seg["slope_rad"])
    # Local X along pipe, Local Y = (-sin yaw, cos yaw, 0), Local Z = (-sin p * cos y ...)?
    # Match Stonefish ZYX euler (0, -slope, yaw) matrix columns exactly:
    # pitch = -slope, yaw = yaw
    cp, sp = math.cos(-slope), math.sin(-slope)
    cy, sy = math.cos(yaw), math.sin(yaw)
    e_x = np.array([cp * cy, cp * sy, -sp], dtype=np.float64)
    e_y = np.array([-sy, cy, 0.0], dtype=np.float64)
    e_z = np.array([sp * cy, sp * sy, cp], dtype=np.float64)

    r_eff = float(seg["radius"]) + radial_offset
    normal = math.cos(ang_rad) * e_y + math.sin(ang_rad) * e_z
    normal /= max(1e-9, float(np.linalg.norm(normal)))
    center = p0 + e_x * s_local
    return center + normal * r_eff, normal


def blend_stamp_into_atlas(
    albedo: np.ndarray,
    normal: np.ndarray,
    stamp_rgba: np.ndarray,
    stamp_norm: np.ndarray,
    u_center: float,
    v_cyl: float,
    du: float,
    dv: float,
) -> None:
    """Alpha-composite a defect stamp with normal perturbation directly onto cylindrical pipe atlas (handles V wrap)."""
    ah, aw, _ = albedo.shape
    pw = max(24, int(round(du * aw)))
    ph = max(24, int(round(dv * ah)))
    s_rgb = np.array(Image.fromarray(stamp_rgba).resize((pw, ph), Image.Resampling.BILINEAR), dtype=np.float32)
    s_nrm = np.array(Image.fromarray(stamp_norm).resize((pw, ph), Image.Resampling.BILINEAR), dtype=np.float32)

    cx = int(round(u_center * aw))
    # Stonefish flips PNG vertically -> v_cyl corresponds to image row (1 - v_cyl) * ah
    cy = int(round((1.0 - v_cyl) * ah))
    x0 = cx - pw // 2
    y0 = cy - ph // 2

    src_x0 = max(0, -x0)
    src_x1 = min(pw, aw - x0)
    if src_x1 <= src_x0:
        return
    dst_x0 = x0 + src_x0
    dst_x1 = x0 + src_x1

    # Wrap vertically across cylinder circumference seam!
    rows_dst = (np.arange(y0, y0 + ph) % ah)
    patch_a = (s_rgb[:, src_x0:src_x1, 3:4] / 255.0)
    patch_c = s_rgb[:, src_x0:src_x1, :3]
    patch_n = s_nrm[:, src_x0:src_x1, :]

    cur_c = albedo[rows_dst, dst_x0:dst_x1, :]
    albedo[rows_dst, dst_x0:dst_x1, :] = cur_c * (1.0 - patch_a) + patch_c * patch_a

    # RNM-lite additive normal blend
    cur_n = normal[rows_dst, dst_x0:dst_x1, :] - 127.5
    add_n = (patch_n - 127.5) * patch_a
    comb_n = np.clip(127.5 + cur_n + add_n, 0.0, 255.0)
    normal[rows_dst, dst_x0:dst_x1, :] = comb_n


# ---------------------------------------------------------------------------
# Placement Generator (Hotspots + Clock Diversity + Table 2B Counts)
# ---------------------------------------------------------------------------
def build_defect_catalog_for_network(
    gt_net: Dict, count_per_case: int, num_distractors: int, rng: np.random.Generator,
    imported_defects: Optional[List[Dict]] = None
) -> Tuple[List[Dict], List[Dict]]:
    """Allocate >= 360 Table-2B defects non-uniformly across network + >= 110 distractors."""
    pipes = gt_net["pipes"]
    all_segs: List[Dict] = []
    for pid, pinfo in pipes.items():
        for s in pinfo["segments"]:
            s_copy = dict(s)
            s_copy["pipe_id"] = pid
            s_copy["diameter"] = pinfo["diameter_m"]
            s_copy["radius"] = 0.5 * pinfo["diameter_m"]
            all_segs.append(s_copy)

    # Identify segments eligible for hotspots vs clean stretches (non-uniform!)
    # Pick ~6 hotspot centers of 3m (10-15 defects inside 3m!) and preserve several 5-8m clean stretches!
    clean_segs = {("main", 1), ("main", 7), ("main", 18), ("branch_t", 4), ("branch_y", 5)}
    freespan_s0, freespan_s1 = gt_net["special_features"]["freespan_section_m"]

    eligible_segs = [s for s in all_segs if (s["pipe_id"], s["seg_idx"]) not in clean_segs]
    freespan_segs = [
        s for s in eligible_segs
        if (s["pipe_id"] == "main" and freespan_s0 <= s["s_start"] <= freespan_s1)
        or (s["pipe_id"] == "branch_t" and "overpass" in s["tag"])
    ]

    # Pick 7 dense hotspot segments across main & branches
    hotspot_segs = rng.choice(len(eligible_segs), size=min(8, len(eligible_segs)), replace=False)
    hotspot_idx_set = set(int(i) for i in hotspot_segs)

    defects: List[Dict] = []
    did = 0
    for case_idx, (case_key, group, _, subtypes) in enumerate(TABLE_2B_CASES):
        for k in range(count_per_case):
            did += 1
            sev = SEVERITIES[k % 3]
            sub = subtypes[k % len(subtypes)]

            # 30% of defects sit inside dense hotspots (10-15 defects / 3m); remainder distributed over eligible
            # Ensure bottom 6h defects go exclusively on free-span / elevated overpass!
            use_bottom_6h = (k % 6 == 4) and len(freespan_segs) > 0
            if use_bottom_6h:
                seg = freespan_segs[int(rng.integers(0, len(freespan_segs)))]
                clk_hr = 6
            elif k % 3 == 0 and hotspot_idx_set:
                seg = eligible_segs[list(hotspot_idx_set)[(case_idx + k) % len(hotspot_idx_set)]]
                clk_hr = int(rng.choice([12, 1, 2, 3, 9, 10, 11]))
            else:
                seg = eligible_segs[int(rng.integers(0, len(eligible_segs)))]
                clk_hr = int(rng.choice([12, 12, 1, 2, 3, 9, 10, 11]))

            s_loc = float(rng.uniform(0.32, max(0.45, seg["length"] - 0.32)))
            s_global = float(seg["s_start"]) + s_loc
            ang_rad, clk_str, v_cyl, theta_top_rad = clock_to_angle_and_v(clk_hr, float(rng.uniform(-10.0, 10.0)))

            # Physical dimensions by severity
            if "longitudinal_long" in sub:
                L_m = float(rng.uniform(1.05, 1.45))
                W_m = {"minor": 0.015, "moderate": 0.032, "severe": 0.065}[sev]
            elif group == "crack":
                L_m = {"minor": 0.22, "moderate": 0.42, "severe": 0.68}[sev]
                W_m = {"minor": 0.008, "moderate": 0.022, "severe": 0.048}[sev]
            elif "large_50pct" in sub:
                L_m = {"minor": 0.35, "moderate": 0.52, "severe": 0.78}[sev]
                W_m = float(seg["diameter"] * math.pi * 0.56)
            else:
                L_m = {"minor": 0.20, "moderate": 0.38, "severe": 0.62}[sev]
                W_m = {"minor": 0.14, "moderate": 0.26, "severe": 0.42}[sev]

            xyz_ned, nrm_ned = compute_world_pose_on_seg(seg, s_loc, ang_rad, radial_offset=0.0)
            has_gas = ("leak" in sub or group == "leak" or "gas" in sub)
            defects.append(
                {
                    "defect_id": f"D{did:04d}",
                    "case_key": case_key,
                    "group": group,
                    "type": group,
                    "subtype": sub,
                    "severity": sev,
                    "pipe_id": seg["pipe_id"],
                    "seg_idx": seg["seg_idx"],
                    "chainage_m": round(s_global, 3),
                    "s_local_m": round(s_loc, 3),
                    "seg_length_m": float(seg["length"]),
                    "seg_radius_m": float(seg["radius"]),
                    "clock_position": clk_str,
                    "clock_hour": clk_hr,
                    "theta_from_top_rad": round(theta_top_rad, 4),
                    "cyl_ang_rad": round(ang_rad, 4),
                    "cyl_v": round(v_cyl, 4),
                    "length_m": round(L_m, 3),
                    "width_m": round(W_m, 3),
                    "position_ned": [round(float(v), 4) for v in xyz_ned],
                    "normal_ned": [round(float(v), 4) for v in nrm_ned],
                    "has_gas_leak": has_gas,
                    "stamp_seed": int(did * 131 + rng.integers(1, 999)),
                    "source": "sim_procedural",
                }
            )

    # Optional externally imported defects from Stage 5B.5 (--import-defects)
    if imported_defects:
        for imp in imported_defects:
            did += 1
            pid = imp.get("pipe_id", "main")
            p_segs = [s for s in all_segs if s["pipe_id"] == pid] or all_segs
            ch = float(imp.get("chainage_m", 10.0))
            seg = next((s for s in p_segs if s["s_start"] <= ch <= s["s_end"]), p_segs[-1])
            s_loc = max(0.2, min(seg["length"] - 0.2, ch - seg["s_start"]))
            clk_hr = int(str(imp.get("clock_position", "12h")).rstrip("h") or 12)
            ang_rad, clk_str, v_cyl, theta_top_rad = clock_to_angle_and_v(clk_hr)
            xyz_ned, nrm_ned = compute_world_pose_on_seg(seg, s_loc, ang_rad)
            grp = imp.get("type", "crack")
            defects.append(
                {
                    "defect_id": imp.get("defect_id", f"IMP{did:04d}"),
                    "case_key": "imported_custom",
                    "group": grp,
                    "type": grp,
                    "subtype": imp.get("subtype", "imported"),
                    "severity": imp.get("severity", "moderate"),
                    "pipe_id": seg["pipe_id"],
                    "seg_idx": seg["seg_idx"],
                    "chainage_m": round(ch, 3),
                    "s_local_m": round(s_loc, 3),
                    "seg_length_m": float(seg["length"]),
                    "seg_radius_m": float(seg["radius"]),
                    "clock_position": clk_str,
                    "clock_hour": clk_hr,
                    "theta_from_top_rad": round(theta_top_rad, 4),
                    "cyl_ang_rad": round(ang_rad, 4),
                    "cyl_v": round(v_cyl, 4),
                    "length_m": float(imp.get("length_m", 0.35)),
                    "width_m": float(imp.get("width_m", 0.12)),
                    "position_ned": [round(float(v), 4) for v in xyz_ned],
                    "normal_ned": [round(float(v), 4) for v in nrm_ned],
                    "has_gas_leak": False,
                    "stamp_seed": int(did * 197 + 17),
                    "source": "imported",
                }
            )

    # Non-defect distractors (>= 100) for false-alarm benchmarking
    distractors: List[Dict] = []
    for idx in range(num_distractors):
        seg = all_segs[int(rng.integers(0, len(all_segs)))]
        dtp = DISTRACTOR_TYPES[idx % len(DISTRACTOR_TYPES)]
        s_loc = float(rng.uniform(0.3, max(0.5, seg["length"] - 0.3)))
        clk_hr = int(rng.choice([12, 1, 2, 3, 9, 10, 11]))
        ang_rad, clk_str, v_cyl, _ = clock_to_angle_and_v(clk_hr, float(rng.uniform(-12, 12)))
        xyz_ned, nrm_ned = compute_world_pose_on_seg(seg, s_loc, ang_rad)
        distractors.append(
            {
                "distractor_id": f"DIST{idx + 1:04d}",
                "type": dtp,
                "pipe_id": seg["pipe_id"],
                "seg_idx": seg["seg_idx"],
                "chainage_m": round(float(seg["s_start"]) + s_loc, 3),
                "s_local_m": round(s_loc, 3),
                "seg_length_m": float(seg["length"]),
                "seg_radius_m": float(seg["radius"]),
                "cyl_v": round(v_cyl, 4),
                "clock_position": clk_str,
                "length_m": round(float(rng.uniform(0.25, 0.55)), 3),
                "width_m": round(float(rng.uniform(0.16, 0.36)), 3),
                "position_ned": [round(float(v), 4) for v in xyz_ned],
                "normal_ned": [round(float(v), 4) for v in nrm_ned],
                "stamp_seed": int((idx + 5000) * 173),
            }
        )
    return defects, distractors


# ---------------------------------------------------------------------------
# Main Generation Pipeline: Stamps, Network Atlas / Decal, Defect Gallery, Reports
# ---------------------------------------------------------------------------
def build_stamps_library(synth: ProceduralStampSynthesizer, per_group: int = 45) -> Dict[str, List[Tuple[str, str]]]:
    """Generate and save >= 40 unique 1024x1024 RGBA + normal stamps per defect group."""
    groups = ("crack", "corrosion", "wear", "coating", "hardware_joint", "leak", "biofouling", "combined")
    index: Dict[str, List[Tuple[str, str]]] = {}
    for gi, grp in enumerate(groups):
        grp_dir = STAMPS_DIR / grp
        grp_dir.mkdir(parents=True, exist_ok=True)
        sub_pool = [sub for _, g, _, subs in TABLE_2B_CASES if g == grp for sub in subs]
        entries: List[Tuple[str, str]] = []
        for k in range(per_group):
            rgba_p = grp_dir / f"stamp_{k:02d}_rgba.png"
            norm_p = grp_dir / f"stamp_{k:02d}_normal.png"
            if not rgba_p.exists() or not norm_p.exists():
                lrng = np.random.default_rng(10000 + gi * 500 + k)
                sub = sub_pool[k % len(sub_pool)]
                sev = SEVERITIES[k % 3]
                rgba_u8, norm_u8 = synth.synthesize(grp, sub, sev, lrng, out_size=1024)
                Image.fromarray(rgba_u8, "RGBA").save(rgba_p, compress_level=1)
                Image.fromarray(norm_u8, "RGB").save(norm_p, compress_level=1)
            entries.append((str(rgba_p), str(norm_p)))
        index[grp] = entries
    print(f"[STAMPS] Ready: {len(groups)} groups x {per_group} = {len(groups) * per_group} unique 1024x1024 RGBA+normal stamps")
    return index


def bake_segment_atlases_and_write_scn(
    gt_net: Dict,
    defects: List[Dict],
    distractors: List[Dict],
    synth: ProceduralStampSynthesizer,
    mode: str,
    seed: int,
) -> None:
    """Apply defects/distractors to network in either 'atlas' (baked) or 'decal' (360 separate static entities)."""
    base_alb = np.array(Image.open(DATA_DIR / "network" / "texture" / "pipe_main_albedo.png").convert("RGB").resize((1024, 512), Image.Resampling.BILINEAR), dtype=np.float32)
    base_nrm = np.array(Image.open(DATA_DIR / "network" / "texture" / "pipe_main_normal.png").convert("RGB").resize((1024, 512), Image.Resampling.BILINEAR), dtype=np.float32)
    br_alb = np.array(Image.open(DATA_DIR / "network" / "texture" / "pipe_branch_albedo.png").convert("RGB").resize((1024, 512), Image.Resampling.BILINEAR), dtype=np.float32)
    br_nrm = np.array(Image.open(DATA_DIR / "network" / "texture" / "pipe_branch_normal.png").convert("RGB").resize((1024, 512), Image.Resampling.BILINEAR), dtype=np.float32)

    by_seg_def = defaultdict(list)
    by_seg_dist = defaultdict(list)
    for d in defects:
        by_seg_def[(d["pipe_id"], d["seg_idx"])].append(d)
    for dt in distractors:
        by_seg_dist[(dt["pipe_id"], dt["seg_idx"])].append(dt)

    looks_lines = ['<?xml version="1.0"?>\n<scenario>\n    <looks>\n']
    def_scn_lines = ['<?xml version="1.0"?>\n<scenario>\n']

    # Build u_repeat=1.0 cylinder meshes for all segment dimensions so atlases align 1:1!
    uv1_rel: Dict[Tuple[float, float], str] = {}
    for pid, pinfo in gt_net["pipes"].items():
        d_m = pinfo["diameter_m"]
        r_m = 0.5 * d_m
        for seg in pinfo["segments"]:
            key = (d_m, round(seg["length"], 3))
            if key not in uv1_rel:
                d_cm = int(round(d_m * 100))
                l_tag = f"{key[1]:.3f}".replace(".", "p")
                rel = f"network/mesh/pipe_uv1_d{d_cm}_{l_tag}m.obj"
                build_pipe_uv1_mesh(seg["length"], r_m).write_obj(DATA_DIR / rel)
                uv1_rel[key] = rel

    if mode == "atlas":
        ATLAS_DIR.mkdir(parents=True, exist_ok=True)
        seg_look_map: Dict[Tuple[str, int], str] = {}
        baked_count = 0
        for pid, pinfo in gt_net["pipes"].items():
            for seg in pinfo["segments"]:
                skey = (pid, seg["seg_idx"])
                dlist = by_seg_def.get(skey, [])
                dtlist = by_seg_dist.get(skey, [])
                if not dlist and not dtlist:
                    seg_look_map[skey] = "net_pipe_main" if pid == "main" else "net_pipe_branch"
                    continue
                alb = (base_alb if pid == "main" else br_alb).copy()
                nrm = (base_nrm if pid == "main" else br_nrm).copy()
                circ = max(0.5, math.pi * pinfo["diameter_m"])

                for dt in dtlist:
                    lrng = np.random.default_rng(dt["stamp_seed"])
                    s_rgba, s_nrm = synth.synthesize_distractor(dt["type"], lrng, out_size=256)
                    u_c = dt["s_local_m"] / max(0.5, seg["length"])
                    du = max(0.04, dt["length_m"] / max(0.5, seg["length"]))
                    dv = max(0.06, dt["width_m"] / circ)
                    blend_stamp_into_atlas(alb, nrm, s_rgba, s_nrm, u_c, dt["cyl_v"], du, dv)

                for d in dlist:
                    lrng = np.random.default_rng(d["stamp_seed"])
                    s_rgba, s_nrm = synth.synthesize(d["group"], d["subtype"], d["severity"], lrng, out_size=512)
                    u_c = d["s_local_m"] / max(0.5, seg["length"])
                    du = max(0.05, d["length_m"] / max(0.5, seg["length"]))
                    dv = max(0.07, d["width_m"] / circ)
                    blend_stamp_into_atlas(alb, nrm, s_rgba, s_nrm, u_c, d["cyl_v"], du, dv)

                lname = f"net_seg_{pid}_{seg['seg_idx']:02d}"
                ap = ATLAS_DIR / f"{lname}_albedo.png"
                np_ = ATLAS_DIR / f"{lname}_normal.png"
                Image.fromarray(np.clip(alb, 0, 255).astype(np.uint8), "RGB").save(ap, compress_level=1)
                Image.fromarray(np.clip(nrm, 0, 255).astype(np.uint8), "RGB").save(np_, compress_level=1)
                looks_lines.append(
                    f'        <look name="{lname}" gray="1.0" roughness="0.55" metalness="0.22" '
                    f'texture="network/texture/atlases/{lname}_albedo.png" '
                    f'normal_map="network/texture/atlases/{lname}_normal.png"/>\n'
                )
                seg_look_map[skey] = lname
                baked_count += 1

        # Update NetPipe_ look and u=1 mesh inside network_pipeline.scn
        np_txt = (SCENARIOS_DIR / "network_pipeline.scn").read_text(encoding="utf-8")
        for (pid, sidx), lname in seg_look_map.items():
            # Rewrite segment block safely
            tag_name = f'NetPipe_{pid}_{sidx:02d}'
            idx0 = np_txt.find(f'<static name="{tag_name}"')
            if idx0 >= 0:
                idx1 = np_txt.find("</static>", idx0)
                blk = np_txt[idx0:idx1]
                pinfo = gt_net["pipes"][pid]
                seg = pinfo["segments"][sidx]
                mesh_rel = uv1_rel[(pinfo["diameter_m"], round(seg["length"], 3))]
                old_mesh = f"network/mesh/pipe_d{int(round(pinfo['diameter_m']*100))}_{seg['length']:.3f}".replace(".", "p")
                blk_new = blk.replace('name="net_pipe_main"', f'name="{lname}"').replace('name="net_pipe_branch"', f'name="{lname}"')
                blk_new = blk_new.replace("pipe_d", "pipe_uv1_d")
                np_txt = np_txt[:idx0] + blk_new + np_txt[idx1:]
        (SCENARIOS_DIR / "network_pipeline.scn").write_text(np_txt, encoding="utf-8")
        print(f"[ATLAS] Baked {len(defects)} defects + {len(distractors)} distractors into {baked_count} 1024x512 segment atlases")

    else:  # mode == "decal" (unbaked benchmark: separate contoured <static> entity per defect!)
        DECAL_TEX_DIR.mkdir(parents=True, exist_ok=True)
        # Create contour patch meshes for D=0.50 & D=0.30
        patch_d50 = "network/mesh/def_patch_d50.obj"
        patch_d30 = "network/mesh/def_patch_d30.obj"
        build_defect_patch_mesh(0.42, 0.65, 0.25, 0.005).write_obj(DATA_DIR / patch_d50)
        build_defect_patch_mesh(0.32, 0.72, 0.15, 0.005).write_obj(DATA_DIR / patch_d30)
        # Keep decal looks at 45 per group (clean 360 look pool) with pipe-coated skirt blend
        pipe_rgb = np.array([175.0, 160.0, 72.0], dtype=np.float32)
        for d in defects:
            lrng = np.random.default_rng(d["stamp_seed"])
            rgba, nrm = synth.synthesize(d["group"], d["subtype"], d["severity"], lrng, out_size=1024)
            a = rgba[:, :, 3:4].astype(np.float32) / 255.0
            comp_rgb = np.clip(pipe_rgb[None, None, :] * (1.0 - a) + rgba[:, :, :3].astype(np.float32) * a, 0, 255).astype(np.uint8)
            fn_a = f"{d['defect_id']}_albedo.png"
            fn_n = f"{d['defect_id']}_normal.png"
            Image.fromarray(comp_rgb, "RGB").save(DECAL_TEX_DIR / fn_a, compress_level=1)
            Image.fromarray(nrm, "RGB").save(DECAL_TEX_DIR / fn_n, compress_level=1)
            lname = f"look_{d['defect_id']}"
            looks_lines.append(
                f'        <look name="{lname}" gray="1.0" roughness="0.62" metalness="0.18" '
                f'texture="defects_v2/decal_tex/{fn_a}" normal_map="defects_v2/decal_tex/{fn_n}"/>\n'
            )
            seg = gt_net["pipes"][d["pipe_id"]]["segments"][d["seg_idx"]]
            pmesh = patch_d50 if d["pipe_id"] == "main" else patch_d30
            s_yaw = float(seg["yaw_rad"])
            s_slp = float(seg["slope_rad"])
            s_loc = float(d["s_local_m"])
            # Position patch at segment centerline s_loc rolled around local X by theta_from_top_rad!
            p0 = np.array(seg["p_start"], dtype=np.float64)
            p1 = np.array(seg["p_end"], dtype=np.float64)
            dir_v = (p1 - p0) / max(1e-6, float(np.linalg.norm(p1 - p0)))
            cpos = p0 + dir_v * s_loc
            def_scn_lines.append(
                f"""    <static name="NetDef_{d['defect_id']}_{d['group']}" type="model">
        <physical><mesh filename="{pmesh}" scale="1.0" convex="true"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="{pmesh}" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Steel"/><look name="{lname}"/>
        <world_transform xyz="{cpos[0]:.4f} {cpos[1]:.4f} {cpos[2]:.4f}" rpy="{d['theta_from_top_rad']:.4f} {-s_slp:.5f} {s_yaw:.5f}"/>
    </static>\n"""
            )
        print(f"[DECAL] Created {len(defects)} separate 3D static decal entities + 1024px textures (benchmark mode)")

    looks_lines.append("    </looks>\n</scenario>\n")
    def_scn_lines.append("</scenario>\n")
    (SCENARIOS_DIR / "network_looks_defects.scn").write_text("".join(looks_lines), encoding="utf-8")
    (SCENARIOS_DIR / "network_defects.scn").write_text("".join(def_scn_lines), encoding="utf-8")

    # Wire includes cleanly into pipeline_network.scn
    master_p = SCENARIOS_DIR / "pipeline_network.scn"
    mtxt = master_p.read_text(encoding="utf-8")
    inc_a = '<include file="$(find mola_auv_sim)/scenarios/network_looks_defects.scn"/>'
    inc_b = '<include file="$(find mola_auv_sim)/scenarios/network_defects.scn"/>'
    if inc_a not in mtxt:
        mtxt = mtxt.replace(
            '<include file="$(find mola_auv_sim)/scenarios/network_looks.scn"/>',
            '<include file="$(find mola_auv_sim)/scenarios/network_looks.scn"/>\n    ' + inc_a,
        )
    if inc_b not in mtxt:
        mtxt = mtxt.replace(
            '<include file="$(find mola_auv_sim)/scenarios/network_pipeline.scn"/>',
            '<include file="$(find mola_auv_sim)/scenarios/network_pipeline.scn"/>\n    ' + inc_b,
        )
    master_p.write_text(mtxt, encoding="utf-8")


# ---------------------------------------------------------------------------
# Defect Gallery Scene Builder (>= 1000 Defects on Parallel Pipe Racks)
# ---------------------------------------------------------------------------
def build_defect_gallery(count_per_case: int, synth: ProceduralStampSynthesizer, seed: int) -> List[Dict]:
    """Generate defect_gallery.scn with >= 1,200 defects across 30 parallel 20m elevated racks."""
    rng = np.random.default_rng(seed + 777)
    GAL_ATLAS_DIR.mkdir(parents=True, exist_ok=True)
    GAL_MESH_DIR.mkdir(parents=True, exist_ok=True)

    # Create 4m x D=0.44m cylinder (uv1) + simple sand seabed slab
    rack_len = 4.0
    rack_r = 0.22
    build_pipe_uv1_mesh(rack_len, rack_r).write_obj(GAL_MESH_DIR / "gallery_seg_4m.obj")

    base_alb = np.array(Image.open(DATA_DIR / "network" / "texture" / "pipe_main_albedo.png").convert("RGB").resize((1024, 512), Image.Resampling.BILINEAR), dtype=np.float32)
    base_nrm = np.array(Image.open(DATA_DIR / "network" / "texture" / "pipe_main_normal.png").convert("RGB").resize((1024, 512), Image.Resampling.BILINEAR), dtype=np.float32)

    total_target = count_per_case * len(TABLE_2B_CASES)  # 50 * 24 = 1,200
    n_racks = 30
    segs_per_rack = 5  # 30 * 5 = 150 segments (20 m each rack -> 8 defects per 4m segment = 1,200!)
    total_segs = n_racks * segs_per_rack

    # Generate all 1,200 gallery defect specs first
    gal_defects: List[Dict] = []
    gid = 0
    for cidx, (ckey, grp, _, subs) in enumerate(TABLE_2B_CASES):
        for k in range(count_per_case):
            gid += 1
            sev = SEVERITIES[k % 3]
            sub = subs[k % len(subs)]
            seg_flat = (gid - 1) % total_segs
            rack_id = seg_flat // segs_per_rack
            seg_in_rack = seg_flat % segs_per_rack
            slot_in_seg = (gid - 1) // total_segs  # 0..7 slots along 4m!

            wx_start = 4.0 + seg_in_rack * rack_len
            wy = (rack_id - n_racks * 0.5) * 4.2
            wz = 28.8  # Elevated 1.4m above 30.2m seabed so all clock angles including 6h are unobstructed!

            s_loc = 0.30 + (slot_in_seg + 0.5) * (3.40 / 8.0) + float(rng.uniform(-0.08, 0.08))
            s_loc = max(0.25, min(3.75, s_loc))
            clk_hr = int([12, 1, 2, 3, 6, 9, 10, 11][(gid + cidx) % 8])
            ang_rad, clk_str, v_cyl, theta_top = clock_to_angle_and_v(clk_hr, float(rng.uniform(-8, 8)))

            L_m = float({"minor": 0.22, "moderate": 0.36, "severe": 0.54}[sev])
            W_m = float({"minor": 0.14, "moderate": 0.24, "severe": 0.38}[sev])
            pos_ned = [wx_start + s_loc, wy + rack_r * math.cos(ang_rad), wz + rack_r * math.sin(ang_rad)]
            gal_defects.append(
                {
                    "defect_id": f"G{gid:04d}",
                    "case_key": ckey,
                    "group": grp,
                    "type": grp,
                    "subtype": sub,
                    "severity": sev,
                    "rack_id": rack_id,
                    "seg_in_rack": seg_in_rack,
                    "seg_flat": seg_flat,
                    "s_local_m": round(s_loc, 3),
                    "cyl_ang_rad": round(ang_rad, 4),
                    "cyl_v": round(v_cyl, 4),
                    "clock_position": clk_str,
                    "length_m": L_m,
                    "width_m": W_m,
                    "position_ned": [round(float(v), 4) for v in pos_ned],
                    "center_xyz": [round(wx_start + 2.0, 4), round(wy, 4), wz],
                    "stamp_seed": int(100000 + gid * 149),
                }
            )

    by_flat = defaultdict(list)
    for d in gal_defects:
        by_flat[d["seg_flat"]].append(d)

    looks_lines = ['<?xml version="1.0"?>\n<scenario>\n    <looks>\n']
    pipes_lines = ['<?xml version="1.0"?>\n<scenario>\n']
    circ = math.pi * (2.0 * rack_r)

    print(f"[GALLERY] Baking {len(gal_defects)} unique defects onto {total_segs} gallery segments...")
    for flat_idx in range(total_segs):
        rack_id = flat_idx // segs_per_rack
        seg_in_rack = flat_idx % segs_per_rack
        wx_mid = 4.0 + seg_in_rack * rack_len + 0.5 * rack_len
        wy = (rack_id - n_racks * 0.5) * 4.2
        wz = 28.8

        alb = base_alb.copy()
        nrm = base_nrm.copy()
        for d in by_flat[flat_idx]:
            lrng = np.random.default_rng(d["stamp_seed"])
            s_rgba, s_nrm = synth.synthesize(d["group"], d["subtype"], d["severity"], lrng, out_size=384)
            u_c = d["s_local_m"] / rack_len
            du = max(0.06, d["length_m"] / rack_len)
            dv = max(0.08, d["width_m"] / circ)
            blend_stamp_into_atlas(alb, nrm, s_rgba, s_nrm, u_c, d["cyl_v"], du, dv)

        lname = f"gal_seg_{flat_idx:03d}"
        Image.fromarray(np.clip(alb, 0, 255).astype(np.uint8), "RGB").save(GAL_ATLAS_DIR / f"{lname}_alb.png", compress_level=1)
        Image.fromarray(np.clip(nrm, 0, 255).astype(np.uint8), "RGB").save(GAL_ATLAS_DIR / f"{lname}_nrm.png", compress_level=1)
        looks_lines.append(
            f'        <look name="{lname}" gray="1.0" roughness="0.54" metalness="0.22" '
            f'texture="gallery/texture/{lname}_alb.png" normal_map="gallery/texture/{lname}_nrm.png"/>\n'
        )
        pipes_lines.append(
            f"""    <static name="GalleryPipe_{flat_idx:03d}" type="model">
        <physical><mesh filename="gallery/mesh/gallery_seg_4m.obj" scale="1.0" convex="true"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="gallery/mesh/gallery_seg_4m.obj" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Steel"/><look name="{lname}"/>
        <world_transform xyz="{wx_mid:.3f} {wy:.3f} {wz:.3f}" rpy="0.0 0.0 0.0"/>
    </static>\n"""
        )

    looks_lines.append("    </looks>\n</scenario>\n")
    pipes_lines.append("</scenario>\n")
    (SCENARIOS_DIR / "gallery_looks.scn").write_text("".join(looks_lines), encoding="utf-8")
    (SCENARIOS_DIR / "gallery_pipes.scn").write_text("".join(pipes_lines), encoding="utf-8")

    # Master defect_gallery.scn (flat seabed at z=30.2 + parallel pipe racks + mola robot)
    master = f"""<?xml version="1.0"?>
<scenario>
    <environment>
        <ned latitude="41.7777" longitude="3.0333"/>
        <ocean>
            <water density="1031.0" jerlov="0.28"/>
            <waves height="0.0"/>
            <particles enabled="true"/>
        </ocean>
        <atmosphere>
            <sun azimuth="35.0" elevation="18.0"/>
        </atmosphere>
    </environment>
    <include file="$(find mola_auv_sim)/scenarios/materials_looks.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/inspection_looks.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/gallery_looks.scn"/>
    <static name="GallerySeabed" type="plane">
        <material name="Silt"/><look name="seabed_deep" uv_scale="18.0"/>
        <world_transform xyz="14.0 0.0 30.2" rpy="0.0 0.0 0.0"/>
    </static>
    <include file="$(find mola_auv_sim)/scenarios/gallery_pipes.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/mola_auv_network.scn"/>
</scenario>
"""
    (SCENARIOS_DIR / "defect_gallery.scn").write_text(master, encoding="utf-8")
    (CONFIG_DIR / "gallery_defects_ground_truth.json").write_text(
        json.dumps({"seed": seed, "total_defects": len(gal_defects), "defects": gal_defects}, indent=2),
        encoding="utf-8",
    )
    print(f"[GALLERY] Exported defect_gallery.scn ({len(gal_defects)} defects) + gallery_defects_ground_truth.json")
    return gal_defects


# ---------------------------------------------------------------------------
# Statistics Audit & Markdown Report (`reports/thong_ke_khuyet_tat.md`)
# ---------------------------------------------------------------------------
def write_defect_statistics_report(
    net_defects: List[Dict], gal_defects: List[Dict], net_distractors: List[Dict], stamp_index: Dict, mode: str
) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    net_counts = defaultdict(lambda: defaultdict(int))
    gal_counts = defaultdict(lambda: defaultdict(int))
    for d in net_defects:
        net_counts[d["case_key"]][d["severity"]] += 1
        net_counts[d["case_key"]]["total"] += 1
    for d in gal_defects:
        gal_counts[d["case_key"]][d["severity"]] += 1
        gal_counts[d["case_key"]]["total"] += 1

    lines = [
        "# Thống kê Khuyết tật Thủ tục (Giai đoạn 2 & 2B)\n\n",
        f"- **Tổng khuyết tật cảnh `pipeline_network` (`{mode}`):** **{len(net_defects)}** (ngưỡng >= 300) + **{len(net_distractors)} mẫu gây nhiễu** (ngưỡng >= 100).\n",
        f"- **Tổng khuyết tật cảnh `defect_gallery.scn`:** **{len(gal_defects)}** (ngưỡng >= 1000).\n",
        f"- **Thư viện texture decal (>= 1024 px RGBA + normal map):** **{sum(len(v) for v in stamp_index.values())} biến thể** (`{min(len(v) for v in stamp_index.values())}` biến thể/nhóm, ngưỡng >= 40).\n\n",
        "## Bảng phân bố theo Bảng 2B (Nhóm x Trường hợp x Mức độ)\n\n",
        "| Nhóm | Case Key | Mô tả trường hợp | Network (Nhẹ/Vừa/Nặng = **Tổng**) | Gallery (Nhẹ/Vừa/Nặng = **Tổng**) | Đạt ngưỡng? |\n",
        "|---|---|---|---:|---:|:---:|\n",
    ]
    shortages = 0
    for ckey, grp, vn_lbl, _ in TABLE_2B_CASES:
        nc = net_counts[ckey]
        gc = gal_counts[ckey]
        ok_n = nc["total"] >= 15
        ok_g = gc["total"] >= 50
        ok = ok_n and ok_g
        if not ok:
            shortages += 1
        nt_str = f"{nc['minor']}/{nc['moderate']}/{nc['severe']} = **{nc['total']}**"
        gt_str = f"{gc['minor']}/{gc['moderate']}/{gc['severe']} = **{gc['total']}**"
        if not ok_n:
            nt_str = f"**THIEU ({nt_str})**"
        if not ok_g:
            gt_str = f"**THIEU ({gt_str})**"
        lines.append(f"| `{grp}` | `{ckey}` | {vn_lbl} | {nt_str} | {gt_str} | {'OK' if ok else '**CẦN BÙ**'} |\n")

    lines.append("\n## Phân bố vị trí đồng hồ (`network`)\n\n")
    clk_hist = defaultdict(int)
    for d in net_defects:
        clk_hist[d["clock_position"]] += 1
    for clk in sorted(clk_hist.keys(), key=lambda x: int(x.rstrip("h"))):
        lines.append(f"- `{clk}`: {clk_hist[clk]} mẫu\n")
    lines.append(f"\n- **Số ô dưới ngưỡng:** `{shortages}`\n")
    (REPORTS_DIR / "thong_ke_khuyet_tat.md").write_text("".join(lines), encoding="utf-8")
    print(f"[REPORT] Wrote {REPORTS_DIR / 'thong_ke_khuyet_tat.md'} (shortages={shortages})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--count", type=int, default=360, help="Target total network defects (>= 300; rounded to multiple of 24 >= count)")
    ap.add_argument("--gallery-count", type=int, default=1200, help="Target defect_gallery count (>= 1000)")
    ap.add_argument("--distractors", type=int, default=120, help="Non-defect distractor patches (>= 100)")
    ap.add_argument("--mode", choices=("atlas", "decal"), default="atlas", help="atlas=baked 2K segment atlases; decal=separate 3D decals")
    ap.add_argument("--skip-gallery", action="store_true")
    ap.add_argument("--import-defects", type=Path, default=None, help="Optional JSON/CSV external defect list")
    args = ap.parse_args()

    gt_path = CONFIG_DIR / "network_ground_truth.json"
    if not gt_path.exists():
        raise FileNotFoundError("Run tools/gen_pipeline_network.py first to create config/network_ground_truth.json")
    gt_net = json.loads(gt_path.read_text(encoding="utf-8"))

    imported_defects = None
    if args.import_defects and args.import_defects.exists():
        if args.import_defects.suffix.lower() == ".json":
            imported_defects = json.loads(args.import_defects.read_text(encoding="utf-8")).get("defects", [])
        else:
            import csv
            imported_defects = []
            with args.import_defects.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    imported_defects.append(row)

    n_cases = len(TABLE_2B_CASES)
    per_case_net = max(15, math.ceil(args.count / n_cases))
    per_case_gal = max(50, math.ceil(args.gallery_count / n_cases))
    rng = np.random.default_rng(args.seed)

    synth = ProceduralStampSynthesizer(seed=args.seed, size=1024)
    stamp_index = build_stamps_library(synth, per_group=45)
    net_defects, net_distractors = build_defect_catalog_for_network(
        gt_net, per_case_net, max(100, args.distractors), rng, imported_defects
    )
    bake_segment_atlases_and_write_scn(gt_net, net_defects, net_distractors, synth, args.mode, args.seed)

    # Export network_defects_ground_truth.json
    (CONFIG_DIR / "network_defects_ground_truth.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "mode": args.mode,
                "total_defects": len(net_defects),
                "total_distractors": len(net_distractors),
                "defects": net_defects,
                "distractors": net_distractors,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    gal_gt_p = CONFIG_DIR / "gallery_defects_ground_truth.json"
    if args.skip_gallery:
        gal_defects = json.loads(gal_gt_p.read_text(encoding="utf-8")).get("defects", []) if gal_gt_p.exists() else []
    else:
        gal_defects = build_defect_gallery(per_case_gal, synth, args.seed)
    write_defect_statistics_report(net_defects, gal_defects, net_distractors, stamp_index, args.mode)


if __name__ == "__main__":
    main()
