#!/usr/bin/env python3
"""
Blender 5.3 headless generator for the upgraded coral reef scene `reef2` (and `reef2_rov`).

Features:
  1. 120 x 80 m sloped coral reef terrain (3.0 m shallow crest -> 22.0 m deep foot, 25-40 deg main slope),
     3 deep transverse canyons, 8 volumetric bommie/pinnacle rocks (3.5-7.8 m tall with overhangs built via
     Blender Voxel Remesh + Decimate), 1 swim-through coral arch/cave (width >= 4.2 m, height >= 3.0 m),
     sand patches <= 30% of area, and simplified physical collision meshes (*_phy.obj <= 3000 tris/block).
  2. Dense coral carpet (>= 2000 clusters) covering rock surfaces along real surface normals:
     10 coral/sponge types x 3 shape variants, merged into spatial cells using a single 1024x1024 atlas
     + normal map so total static entities stay <= 150.
  3. Larger, clearly visible 3D fish (650-1400 tris each with full body volume, fins, and protruding eyes):
     12 small reef species (0.55-1.0 m) including a 52-fish orange anthias school on the shallow crest
     and a school swimming directly across the robot's camera within the first 20 s; plus 20 big animals
     (Napoleon wrasse 2.0 m, grouper 1.8 m, reef shark 3.0 m, manta ray 4.5 m wingspan, green sea turtle
     1.3 m, barracuda school 1.5 m) with optional tail-wagging animated parts on sharks & Napoleons.
     All closed Catmull-Rom trajectories clear terrain + rocks by >= 0.8 m with continuous unwrapped yaw.
  4. Continuously curved 3D pipeline (0.5 m diameter, ~195 m long, no straight run > 6 m, R_min >= 3.5 m),
     hugging the sloped seabed with 3 free-span bridges (5-9 m) over canyons, 2 partially buried sand
     sections, flanges every ~11 m, concrete supports at free-span ends, sacrificial anodes, and
     config/reef2_waypoints.csv.

Usage:
  "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" -b --python tools/gen_reef2_blender.py -- --seed 42
"""

import argparse
import hashlib
import math
import pathlib
import random
import re
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = pathlib.Path(__file__).resolve().parents[1]
PKG = ROOT / "simulation/mbari_vehicles_sim/stonefish_ws/src/MOLA_AUV/mola_auv_sim"
OUT = PKG / "data" / "reef2"
MESH_DIR = OUT / "mesh"
TEX_DIR = OUT / "texture"
SCN_DIR = PKG / "scenarios"
CFG_DIR = ROOT / "config"

# World domain in NED: X in [-10, 110] (120 m), Y in [-40, 40] (80 m), Z positive downward (depth)
X_MIN, X_MAX = -10.0, 110.0
Y_MIN, Y_MAX = -40.0, 40.0


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


# ---------------------------------------------------------------------------
# Procedural Texture Synthesis (deterministic numpy -> Blender PNG)
# ---------------------------------------------------------------------------

def save_png(name: str, arr: np.ndarray, is_data: bool = False) -> pathlib.Path:
    """Save HxWx3 float32 [0..1] RGB image (row 0 = top) to TEX_DIR/name.png."""
    arr = np.clip(arr, 0.0, 1.0).astype(np.float32)
    h, w = arr.shape[:2]
    if name in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[name])
    img = bpy.data.images.new(name, width=w, height=h, alpha=False)
    img.colorspace_settings.name = "Non-Color" if is_data else "sRGB"
    rgba = np.concatenate([arr[::-1], np.ones((h, w, 1), dtype=np.float32)], axis=2)
    img.pixels.foreach_set(rgba.ravel())
    out_path = TEX_DIR / f"{name}.png"
    img.filepath_raw = str(out_path)
    img.file_format = "PNG"
    img.save()
    return out_path


def height_to_normal_rgb(hmap: np.ndarray, strength: float = 2.5) -> np.ndarray:
    """Compute tileable tangent-space normal map from HxW heightfield [0..1]."""
    gx = (np.roll(hmap, -1, axis=1) - np.roll(hmap, 1, axis=1)) * 0.5 * strength
    gy = (np.roll(hmap, -1, axis=0) - np.roll(hmap, 1, axis=0)) * 0.5 * strength
    nx = -gx
    ny = gy
    nz = np.ones_like(hmap)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    return np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1)


def tileable_fbm(n: int, rng: np.random.Generator, octaves: int = 5, base_freq: int = 3) -> np.ndarray:
    """Generate smooth seamlessly tileable 2D fBm [0..1] using periodic Fourier harmonics."""
    yy, xx = np.mgrid[0:n, 0:n] / float(n) * (2.0 * np.pi)
    acc = np.zeros((n, n), dtype=np.float64)
    amp = 1.0
    for o in range(octaves):
        fmin = max(1, base_freq * (2 ** o) // 2)
        fmax = max(fmin + 2, base_freq * (2 ** o) + 2)
        for _ in range(10):
            fx = int(rng.integers(fmin, fmax))
            fy = int(rng.integers(fmin, fmax)) * int(rng.choice((-1, 1)))
            ph = float(rng.uniform(0.0, 2.0 * np.pi))
            acc += amp * np.sin(fx * xx + fy * yy + ph)
        amp *= 0.52
    acc = (acc - acc.min()) / (acc.max() - acc.min() + 1e-8)
    return acc.astype(np.float32)


def generate_terrain_and_atlas_textures(seed: int):
    rng = np.random.default_rng(seed + 101)

    # 1) Reef rock texture (1024x1024): dark crevices, warm sunlit coralline tops
    n = 1024
    h_macro = tileable_fbm(n, rng, octaves=5, base_freq=2)
    h_micro = tileable_fbm(n, rng, octaves=4, base_freq=8)
    h_rock = np.clip(0.68 * h_macro + 0.24 * h_micro + 0.08 * rng.random((n, n)), 0.0, 1.0)
    # Darken crevices strongly, brighten ridges with warm limestone / subtle coralline algae tints
    crevice = np.clip((h_rock - 0.15) / 0.85, 0.0, 1.0) ** 1.15
    col_dark = np.array([0.11, 0.12, 0.14], dtype=np.float32)
    col_mid = np.array([0.38, 0.35, 0.30], dtype=np.float32)
    col_hi = np.array([0.66, 0.60, 0.48], dtype=np.float32)
    rock_rgb = np.where(
        crevice[..., None] < 0.5,
        col_dark + (col_mid - col_dark) * (crevice[..., None] * 2.0),
        col_mid + (col_hi - col_mid) * ((crevice[..., None] - 0.5) * 2.0),
    )
    # Subtle coralline pink/olive mineral patches on rock
    moss = np.clip((tileable_fbm(n, rng, octaves=3, base_freq=3) - 0.58) * 3.0, 0.0, 0.35)
    rock_rgb = rock_rgb * (1.0 - moss[..., None]) + np.array([0.52, 0.32, 0.40], dtype=np.float32) * moss[..., None]
    save_png("terrain_rock", rock_rgb)
    save_png("terrain_rock_n", height_to_normal_rgb(h_rock, strength=4.2), is_data=True)

    # 2) Bright coral sand texture (1024x1024): soft ripples + fine shell grains
    yy, xx = np.mgrid[0:n, 0:n] / float(n) * (2.0 * np.pi)
    rip = 0.5 + 0.5 * np.sin(7.0 * xx + 1.4 * np.sin(3.0 * yy) + 0.6 * np.sin(5.0 * xx - 2.0 * yy))
    h_sand = np.clip(0.55 * rip + 0.30 * tileable_fbm(n, rng, octaves=3, base_freq=4) + 0.15 * rng.random((n, n)), 0.0, 1.0)
    sand_rgb = np.array([0.88, 0.82, 0.67], dtype=np.float32) * (0.76 + 0.30 * h_sand[..., None])
    save_png("terrain_sand", sand_rgb)
    save_png("terrain_sand_n", height_to_normal_rgb(h_sand, strength=2.6), is_data=True)

    # 3) Single 4x4 Coral Atlas (1024x1024, 16 rich coral/sponge palettes matching tropical reference)
    # Each tile 256x256: vertical gradient from shadowed base (bottom) to luminous tip (top) + polyp texture
    palettes = [
        ((0.46, 0.38, 0.16), (0.98, 0.90, 0.62)),  # 0: warm cream-yellow (dominant staghorn/table)
        ((0.44, 0.35, 0.24), (0.92, 0.82, 0.64)),  # 1: light beige-tan
        ((0.48, 0.16, 0.04), (1.00, 0.56, 0.16)),  # 2: vibrant coral orange
        ((0.48, 0.12, 0.28), (1.00, 0.56, 0.78)),  # 3: reef pink
        ((0.36, 0.05, 0.38), (0.88, 0.34, 0.86)),  # 4: magenta-orchid
        ((0.22, 0.08, 0.44), (0.68, 0.50, 0.98)),  # 5: lavender-purple
        ((0.05, 0.30, 0.34), (0.34, 0.94, 0.88)),  # 6: turquoise-mint
        ((0.38, 0.26, 0.10), (0.95, 0.76, 0.36)),  # 7: golden mustard
        ((0.46, 0.08, 0.08), (0.98, 0.34, 0.28)),  # 8: crimson-coral red
        ((0.20, 0.34, 0.08), (0.72, 0.94, 0.38)),  # 9: lime-chartreuse
        ((0.42, 0.20, 0.16), (0.98, 0.72, 0.62)),  # 10: peach-salmon
        ((0.30, 0.14, 0.36), (0.80, 0.62, 0.92)),  # 11: lilac-violet
        ((0.32, 0.28, 0.18), (0.84, 0.78, 0.58)),  # 12: pale sand-ivory
        ((0.08, 0.24, 0.42), (0.42, 0.78, 0.98)),  # 13: sky-aqua
        ((0.44, 0.22, 0.06), (0.94, 0.58, 0.24)),  # 14: barrel sponge ochre
        ((0.38, 0.10, 0.22), (0.94, 0.42, 0.58)),  # 15: rose-berry
    ]
    atlas = np.zeros((1024, 1024, 3), dtype=np.float32)
    atlas_h = np.zeros((1024, 1024), dtype=np.float32)
    tile = 256
    for idx, (lo, hi) in enumerate(palettes):
        r, c = divmod(idx, 4)
        y0, x0 = r * tile, c * tile
        t = np.linspace(1.0, 0.0, tile, dtype=np.float32)[:, None] ** 0.75
        u = np.linspace(0.0, 2.0 * np.pi, tile, dtype=np.float32)[None, :]
        v = np.linspace(0.0, 2.0 * np.pi, tile, dtype=np.float32)[:, None]
        if idx in (0, 1, 7, 12):
            # fine polyp ridges / brain grooves
            pat = 0.5 + 0.5 * np.sin(14 * u + 2.5 * np.sin(8 * v)) * np.cos(14 * v + 2.5 * np.sin(8 * u))
        elif idx in (14, 15):
            # vertical sponge ribs
            pat = 0.5 + 0.5 * np.sin(18 * u + 0.8 * np.sin(6 * v))
        else:
            # bumpy coral polyps
            pat = 0.5 + 0.5 * np.sin(20 * u) * np.sin(20 * v)
        grain = rng.random((tile, tile)).astype(np.float32)
        ht = np.clip(0.55 * pat + 0.25 * (1.0 - t) + 0.20 * grain, 0.0, 1.0)
        lo_a = np.array(lo, dtype=np.float32)[None, None, :]
        hi_a = np.array(hi, dtype=np.float32)[None, None, :]
        base = lo_a * (1.0 - t[..., None]) + hi_a * t[..., None]
        col = np.clip(base * (0.82 + 0.34 * ht[..., None]), 0.0, 1.0)
        atlas[y0 : y0 + tile, x0 : x0 + tile] = col
        atlas_h[y0 : y0 + tile, x0 : x0 + tile] = ht
    save_png("coral_atlas", atlas)
    save_png("coral_atlas_n", height_to_normal_rgb(atlas_h, strength=3.2), is_data=True)

    # 4) Concrete/steel pipe support & flange texture (512x512)
    m = 512
    h_sup = np.clip(0.6 * tileable_fbm(m, rng, octaves=4, base_freq=4) + 0.4 * rng.random((m, m)), 0.0, 1.0)
    sup_rgb = np.array([0.52, 0.54, 0.52], dtype=np.float32) * (0.72 + 0.36 * h_sup[..., None])
    save_png("pipe_support", sup_rgb)
    save_png("pipe_support_n", height_to_normal_rgb(h_sup, strength=2.4), is_data=True)

    # 5) 5 new vibrant fish textures (256x128)
    generate_new_fish_textures()


def generate_new_fish_textures():
    w, h = 256, 128
    u = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :].repeat(h, 0)
    v = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None].repeat(w, 1)

    def rgb(c):
        return np.ones((h, w, 3), dtype=np.float32) * np.array(c, dtype=np.float32)[None, None, :]

    def mix(a, b, m):
        return a * (1.0 - m[..., None]) + b * m[..., None]

    def add_eye(img, cu=0.12, cv=0.58, r=0.048):
        d = np.hypot((u - cu) * 2.0, v - cv)
        img = mix(img, rgb((1.0, 0.94, 0.72)), np.clip((r - d) / 0.008, 0.0, 1.0))
        img = mix(img, rgb((0.02, 0.02, 0.03)), np.clip((r * 0.58 - d) / 0.006, 0.0, 1.0))
        hl = np.hypot((u - cu + 0.007) * 2.0, v - cv - 0.018)
        return mix(img, rgb((1.0, 1.0, 1.0)), np.clip((r * 0.22 - hl) / 0.004, 0.0, 1.0))

    # Anthias orange (bright electric orange-gold with magenta cheek stripe & glowing fins)
    anth = mix(rgb((1.0, 0.30, 0.04)), rgb((1.0, 0.72, 0.08)), np.clip(v * 1.15, 0.0, 1.0))
    anth = mix(anth, rgb((1.0, 0.20, 0.55)), np.clip((0.06 - np.abs(v - 0.45 - 0.15 * u)) / 0.02, 0.0, 1.0) * (u < 0.38))
    anth = mix(anth, rgb((1.0, 0.45, 0.12)), np.clip((u - 0.78) / 0.08, 0.0, 1.0))
    save_png("fish_anthias_orange", add_eye(anth, 0.12, 0.58, 0.052))

    # Blue-green Chromis (shimmering cyan-aqua back, silvery belly)
    chr_img = mix(rgb((0.76, 0.95, 0.96)), rgb((0.06, 0.78, 0.95)), np.clip((v - 0.25) / 0.55, 0.0, 1.0))
    chr_img = mix(chr_img, rgb((0.15, 0.96, 0.74)), np.clip((v - 0.62) / 0.3, 0.0, 1.0) * 0.6)
    save_png("fish_chromis_cyan", add_eye(chr_img, 0.12, 0.58, 0.050))

    # Golden Damselfish (bright lemon-gold body with royal-blue dorsal edge)
    dams = mix(rgb((1.0, 0.74, 0.04)), rgb((1.0, 0.94, 0.18)), v)
    dams = mix(dams, rgb((0.08, 0.32, 0.96)), np.clip((v - 0.80) / 0.08, 0.0, 1.0))
    save_png("fish_damselfish_gold", add_eye(dams, 0.12, 0.58, 0.050))

    # Green Sea Turtle (olive-amber scutes on carapace, pale cream plastron/flippers with dark scales)
    turt = mix(rgb((0.82, 0.76, 0.56)), rgb((0.26, 0.36, 0.20)), np.clip((v - 0.42) / 0.12, 0.0, 1.0))
    scutes = (np.abs(np.sin(u * 22.0)) < 0.10) | (np.abs(np.sin(v * 16.0)) < 0.10)
    turt = mix(turt, rgb((0.58, 0.46, 0.22)), scutes.astype(np.float32) * (v > 0.45) * 0.75)
    spots = (np.sin(u * 65.0) * np.sin(v * 40.0) > 0.45).astype(np.float32)
    turt = mix(turt, rgb((0.18, 0.22, 0.14)), spots * (v <= 0.45) * 0.55)
    save_png("fish_turtle", add_eye(turt, 0.09, 0.58, 0.032))

    # Barracuda (sleek silver-steel body with dark chevron bars on upper flank)
    bar = mix(rgb((0.90, 0.93, 0.96)), rgb((0.26, 0.38, 0.48)), np.clip((v - 0.48) / 0.22, 0.0, 1.0))
    chev = (np.sin(u * 68.0 - np.abs(v - 0.72) * 14.0) > 0.55).astype(np.float32) * (v > 0.48) * (u > 0.18) * (u < 0.86)
    bar = mix(bar, rgb((0.10, 0.14, 0.20)), chev * 0.72)
    save_png("fish_barracuda", add_eye(bar, 0.08, 0.60, 0.026))


# ---------------------------------------------------------------------------
# Deterministic Mesh Wrapper (Blender X fwd, Y left, Z up -> NED X fwd, Y right, Z down)
# ---------------------------------------------------------------------------

class MeshBuilder:
    def __init__(self):
        self.bm = bmesh.new()
        self.uv = {}

    def vert(self, co, uv=(0.0, 0.0)):
        v = self.bm.verts.new(co)
        self.uv[v] = (float(uv[0]), float(uv[1]))
        return v

    def face(self, vs, two_sided=False):
        try:
            self.bm.faces.new(vs)
        except ValueError:
            return
        if two_sided:
            back = [self.vert(v.co.copy(), self.uv[v]) for v in reversed(vs)]
            try:
                self.bm.faces.new(back)
            except ValueError:
                pass

    def tube(self, pts, radii, seg, uvfn, cap=True):
        rings = []
        n = len(pts)
        prev_a = None
        for i, (p, r) in enumerate(zip(pts, radii)):
            pv = Vector(p)
            d = (Vector(pts[min(i + 1, n - 1)]) - Vector(pts[max(i - 1, 0)])).normalized()
            if prev_a is None:
                a = d.orthogonal().normalized()
            else:
                # Parallel transport (Bishop frame) to avoid twist
                a = prev_a - d * prev_a.dot(d)
                if a.length < 1e-5:
                    a = d.orthogonal()
                a.normalize()
            prev_a = a
            b = d.cross(a)
            ring = []
            for k in range(seg):
                ang = 2.0 * math.pi * k / seg
                co = pv + (a * math.cos(ang) + b * math.sin(ang)) * r
                ring.append(self.vert(co, uvfn(pv, i, k, seg)))
            rings.append(ring)
        for r0, r1 in zip(rings, rings[1:]):
            for k in range(seg):
                self.face([r0[k], r0[(k + 1) % seg], r1[(k + 1) % seg], r1[k]])
        if cap and len(rings) >= 2:
            # Independent planar-UV disk caps (never share side-wall constant-v vertices -> zero NaN tangents!)
            c_top = self.vert(Vector(pts[-1]), (0.5, 0.5))
            top_cap = []
            for k, v_orig in enumerate(rings[-1]):
                ang = 2.0 * math.pi * k / seg
                top_cap.append(self.vert(v_orig.co.copy(), (0.5 + 0.42 * math.cos(ang), 0.5 + 0.42 * math.sin(ang))))
            for k in range(seg):
                self.face([c_top, top_cap[k], top_cap[(k + 1) % seg]])
            c_bot = self.vert(Vector(pts[0]), (0.5, 0.5))
            bot_cap = []
            for k, v_orig in enumerate(rings[0]):
                ang = 2.0 * math.pi * k / seg
                bot_cap.append(self.vert(v_orig.co.copy(), (0.5 + 0.42 * math.cos(ang), 0.5 + 0.42 * math.sin(ang))))
            for k in range(seg):
                self.face([c_bot, bot_cap[(k + 1) % seg], bot_cap[k]])

    def finish(self):
        bmesh.ops.triangulate(self.bm, faces=self.bm.faces[:])
        self.bm.normal_update()
        return self

    def write_obj(self, path: pathlib.Path):
        vs = list(self.bm.verts)
        idx = {v: i + 1 for i, v in enumerate(vs)}
        with open(path, "w", encoding="ascii", newline="\n") as f:
            f.write("# generated by tools/gen_reef2_blender.py (NED: X fwd, Y right, Z down)\n")
            for v in vs:
                f.write(f"v {v.co.x:.5f} {-v.co.y:.5f} {-v.co.z:.5f}\n")
            for v in vs:
                u = self.uv[v]
                f.write(f"vt {u[0]:.4f} {u[1]:.4f}\n")
            for v in vs:
                f.write(f"vn {v.normal.x:.4f} {-v.normal.y:.4f} {-v.normal.z:.4f}\n")
            for fc in self.bm.faces:
                f.write("f " + " ".join(f"{idx[v]}/{idx[v]}/{idx[v]}" for v in fc.verts) + "\n")
        return len(vs), len(self.bm.faces)

    def to_blender_object(self, name: str, collection, loc=(0.0, 0.0, 0.0)):
        me = bpy.data.meshes.new(name)
        uvl = self.bm.loops.layers.uv.new("UVMap")
        for fc in self.bm.faces:
            fc.smooth = True
            for lp in fc.loops:
                lp[uvl].uv = self.uv[lp.vert]
        self.bm.to_mesh(me)
        obj = bpy.data.objects.new(name, me)
        obj.location = loc
        collection.objects.link(obj)
        return obj


def write_blender_mesh_obj_ned(me, path: pathlib.Path, uv_scale: float = 0.25):
    """Write an evaluated Blender Mesh (Blender Z-up) to Stonefish NED OBJ (x, -y, -z)."""
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.normal_update()
    vs = list(bm.verts)
    idx = {v: i + 1 for i, v in enumerate(vs)}
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write("# generated by tools/gen_reef2_blender.py (NED: X fwd, Y right, Z down)\n")
        for v in vs:
            f.write(f"v {v.co.x:.5f} {-v.co.y:.5f} {-v.co.z:.5f}\n")
        for v in vs:
            # Triplanar-like smooth UV projection from 3D rock coordinates
            n = v.normal
            ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
            if az >= ax and az >= ay:
                u, w = v.co.x * uv_scale, v.co.y * uv_scale
            elif ax >= ay:
                u, w = v.co.y * uv_scale, v.co.z * uv_scale
            else:
                u, w = v.co.x * uv_scale, v.co.z * uv_scale
            f.write(f"vt {u:.4f} {w:.4f}\n")
        for v in vs:
            f.write(f"vn {v.normal.x:.4f} {-v.normal.y:.4f} {-v.normal.z:.4f}\n")
        for fc in bm.faces:
            f.write("f " + " ".join(f"{idx[v]}/{idx[v]}/{idx[v]}" for v in fc.verts) + "\n")
    nv, nf = len(vs), len(bm.faces)
    bm.free()
    return nv, nf


def extract_surface_triangles_ned(me, world_offset_ned=(0.0, 0.0, 0.0)):
    """Return list of (center_ned, normal_ned, area) for triangles of a Blender mesh."""
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.normal_update()
    ox, oy, oz = world_offset_ned
    tris = []
    for fc in bm.faces:
        c = fc.calc_center_median()
        n = fc.normal
        # Blender (x, y, z) -> NED (x, -y, -z)
        cn = np.array([c.x + ox, -c.y + oy, -c.z + oz], dtype=np.float64)
        nn = np.array([n.x, -n.y, -n.z], dtype=np.float64)
        l = np.linalg.norm(nn)
        if l > 1e-6:
            nn /= l
            tris.append((cn, nn, float(fc.calc_area())))
    bm.free()
    return tris


# ---------------------------------------------------------------------------
# 2.1 Sloped Reef Terrain (3 m crest -> 22 m deep), 3 Canyons, 8 Bommies, 1 Arch
# ---------------------------------------------------------------------------

# 3 transverse canyons cutting across the slope: (x_center, y_center, half_width, depth_extra, angle_rad)
CANYONS = [
    (25.0, -4.0, 3.0, 2.8, 0.25),
    (53.0, 4.0, 3.4, 3.1, -0.22),
    (79.0, 11.0, 3.2, 2.7, 0.18),
]


def terrain_depth_ned(x: float, y: float) -> float:
    """Continuous sloped reef seabed depth in NED (+Z down), spanning ~3.0 m to ~22.0 m."""
    # Main slope coordinate running diagonally across the 120x80 m reef:
    # Steepest across the central band (slope 28-36 deg), flattening slightly at crest & foot
    s_diag = 0.56 * (x - 42.0) + 0.83 * (y + 2.0)
    # Smooth logistic-like wall with central slope ~32 deg (tan 32 deg = 0.625)
    z = 12.6 + 8.2 * math.tanh(s_diag / 13.8)

    # Secondary along-reef descent from shallow north-west crest toward deep south-east foot
    z += 0.032 * (x - 45.0)

    # Multi-frequency reef ledges, terraces, and organic undulation
    z += 0.85 * math.sin(0.11 * x + 0.07 * y) * math.cos(0.09 * y - 0.04 * x)
    z += 0.42 * math.sin(0.27 * x - 0.23 * y + 0.7)
    z += 0.22 * math.cos(0.51 * x + 0.44 * y + 1.3)
    # Subtle stepped reef terrace effect
    z += 0.28 * math.sin(z * 1.45)

    # Shallow coral crest plateau near (x=8..30, y=-26..-12) reaching ~3.0-4.2 m depth
    d_crest = math.hypot((x - 18.0) / 15.0, (y + 20.0) / 11.0)
    if d_crest < 1.3:
        z -= 1.8 * math.exp(-2.2 * d_crest * d_crest)

    # 3 transverse canyons/chasms (2.8-3.6 m wide, 2.5-3.1 m deep) cutting across the slope
    for cx, cy, hw, dex, ang in CANYONS:
        dx, dy = x - cx, y - cy
        u = dx * math.cos(ang) + dy * math.sin(ang)
        v = -dx * math.sin(ang) + dy * math.cos(ang)
        if abs(u) < hw * 2.4 and abs(v) < 22.0:
            along = math.exp(-((v / 16.0) ** 4))
            across = math.exp(-((u / (hw * 0.75)) ** 2))
            z += dex * along * across

    return max(3.0, min(22.0, z))


def terrain_slope_deg(x: float, y: float) -> float:
    eps = 0.5
    dzdx = (terrain_depth_ned(x + eps, y) - terrain_depth_ned(x - eps, y)) / (2.0 * eps)
    dzdy = (terrain_depth_ned(x, y + eps) - terrain_depth_ned(x, y - eps)) / (2.0 * eps)
    return math.degrees(math.atan(math.hypot(dzdx, dzdy)))


def is_sand_patch(x: float, y: float, z: float, slope: float) -> bool:
    """Return True for sandy floor pockets (~20-26% of area, <= 30%): deep foot & flat canyon floors."""
    # Deep basin floor (sandy apron)
    if z > 20.1 and slope < 15.0:
        return True
    # Two specific flat sandy pockets along the pipe corridor (for buried-pipe sections!)
    d_s1 = math.hypot((x - 40.0) / 7.0, (y + 3.0) / 6.0)
    d_s2 = math.hypot((x - 68.0) / 7.0, (y - 10.0) / 6.0)
    if d_s1 < 1.0 or d_s2 < 1.0:
        return True
    # Canyon bottoms
    for cx, cy, hw, _, ang in CANYONS:
        dx, dy = x - cx, y - cy
        u = dx * math.cos(ang) + dy * math.sin(ang)
        v = -dx * math.sin(ang) + dy * math.cos(ang)
        if abs(u) < hw * 0.55 and abs(v) < 12.0 and slope < 20.0:
            return True
    return False


# 8 Bommies/pinnacles: (name, x, y, radius_m, height_m, seed_offset)
# Placed away from the curved pipeline corridor while framing the slope & crest dramatically!
BOMMIE_SPECS = [
    ("bommie_0", 12.0, -21.0, 4.2, 4.4, 1),   # Shallow crest pinnacle -> top reaches ~2.9-3.2 m!
    ("bommie_1", 19.0, -7.5,  3.8, 5.2, 2),   # Right beside start view, dramatic overhang
    ("bommie_2", 33.0, -22.0, 4.5, 5.8, 3),   # Upper slope cliff pinnacle
    ("bommie_3", 46.0, -14.0, 4.0, 6.4, 4),   # Mid-upper massive coral bommie
    ("bommie_4", 31.0, 12.0,  4.4, 6.8, 5),   # Mid-lower steep tower
    ("bommie_5", 62.0, -8.0,  4.6, 7.2, 6),   # Tall mid-slope pinnacle (7.2 m!)
    ("bommie_6", 69.0, 23.0,  5.0, 7.6, 7),   # Deep-slope towering bommie (7.6 m!)
    ("bommie_7", 89.0, 4.0,   4.8, 6.5, 8),   # Far-slope twin-lobe pinnacle
]

# 1 Swim-through coral arch/cave: (x, y, yaw_rad, span_m, arch_height_m)
ARCH_SPEC = (36.5, -12.5, 0.35, 5.2, 3.8)


def build_voxel_rock_mesh(name: str, lobes, voxel_size: float, vis_ratio: float, phy_ratio: float,
                          seed: int, collection):
    """Build a volumetric overhang rock/arch in Blender using displaced icospheres + Voxel Remesh + Decimate."""
    rng = np.random.default_rng(seed)
    bm = bmesh.new()
    for (cx, cy, cz, rx, ry, rz) in lobes:
        ret = bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
        for v in ret["verts"]:
            p = v.co
            # Deterministic directional bumpiness
            bump = (
                1.0
                + 0.16 * math.sin(2.6 * p.x + 1.9 * p.y + seed)
                + 0.12 * math.cos(3.4 * p.y - 2.3 * p.z + seed * 0.7)
                + 0.08 * math.sin(5.1 * p.z + 4.2 * p.x)
            )
            v.co = Vector((cx + p.x * rx * bump, cy + p.y * ry * bump, cz + p.z * rz * bump))

    me = bpy.data.meshes.new(name + "_raw")
    bm.to_mesh(me)
    bm.free()

    obj = bpy.data.objects.new(name, me)
    collection.objects.link(obj)

    # Voxel remesh merges all overlapping lobes cleanly into a single manifold volumetric rock with overhangs
    rem = obj.modifiers.new("Remesh", "REMESH")
    rem.mode = "VOXEL"
    rem.voxel_size = voxel_size
    rem.use_smooth_shade = True

    sm = obj.modifiers.new("Smooth", "SMOOTH")
    sm.factor = 0.5
    sm.iterations = 2

    dec = obj.modifiers.new("Decimate", "DECIMATE")
    dec.ratio = vis_ratio

    deps = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(deps)
    vis_me = bpy.data.meshes.new_from_object(ev)

    # Collision mesh (<= 3000 tris)
    dec.ratio = phy_ratio
    deps.update()
    ev_phy = obj.evaluated_get(deps)
    phy_me = bpy.data.meshes.new_from_object(ev_phy)
    # Restore visual modifier ratio for saved .blend
    dec.ratio = vis_ratio
    return obj, vis_me, phy_me


def generate_bommies_and_arch(seed: int, coll_rocks):
    """Build 8 overhanging bommies and 1 swim-through arch; return metadata, surface tris, & obstacle list."""
    rock_items = []
    rock_tris = []
    # Ceiling map entries: (x, y, radius, top_z_ned) so fish avoid rocks!
    rock_obstacles = []
    total_vis_tris = 0

    for idx, (bname, bx, by, rad, h_m, so) in enumerate(BOMMIE_SPECS):
        rng = np.random.default_rng(seed + 500 + so * 31)
        base_z = terrain_depth_ned(bx, by)
        # Ensure top stays submerged (>= 2.6 m depth)
        h_eff = min(h_m, max(3.4, base_z - 2.6))
        # Build lobes in local Blender space (Z up, origin at base_z; sink base 1.2 m into seabed)
        lobes = [
            # Sturdy base pedestal
            (0.0, 0.0, 0.2, rad * 0.95, rad * 0.88, 1.8),
            # Mid trunk (slightly narrower to create real overhang above!)
            (0.15, -0.1, h_eff * 0.36, rad * 0.72, rad * 0.68, h_eff * 0.34),
            # Wide overhanging crown cap!
            (-0.25, 0.22, h_eff * 0.72, rad * 1.05, rad * 0.92, h_eff * 0.30),
            # Secondary side shelf overhang
            (rad * 0.45, -rad * 0.22, h_eff * 0.56, rad * 0.58, rad * 0.52, h_eff * 0.22),
            # Top ridge knob
            (-0.1, 0.05, h_eff * 0.90, rad * 0.60, rad * 0.54, h_eff * 0.18),
        ]
        for k in range(3):
            ang = float(rng.uniform(0, 2 * math.pi))
            rr = rad * float(rng.uniform(0.25, 0.60))
            lz = h_eff * float(rng.uniform(0.15, 0.78))
            lobes.append((rr * math.cos(ang), rr * math.sin(ang), lz,
                          rad * float(rng.uniform(0.32, 0.52)),
                          rad * float(rng.uniform(0.30, 0.48)),
                          h_eff * float(rng.uniform(0.18, 0.30))))

        obj, vis_me, phy_me = build_voxel_rock_mesh(
            bname, lobes, voxel_size=0.22, vis_ratio=0.42, phy_ratio=0.10, seed=seed + idx * 17, collection=coll_rocks
        )
        # Position Blender object in Blender Z-up coords: (bx, -by, -base_z)
        obj.location = (bx, -by, -base_z)

        vis_path = MESH_DIR / f"{bname}.obj"
        phy_path = MESH_DIR / f"{bname}_phy.obj"
        _, nvis = write_blender_mesh_obj_ned(vis_me, vis_path, uv_scale=0.22)
        _, nphy = write_blender_mesh_obj_ned(phy_me, phy_path, uv_scale=0.22)
        total_vis_tris += nvis

        # Sample surface triangles in NED world space for coral placement
        tris = extract_surface_triangles_ned(vis_me, (bx, by, base_z))
        rock_tris.extend(tris)
        bpy.data.meshes.remove(vis_me)
        bpy.data.meshes.remove(phy_me)

        top_z = max(2.2, base_z - h_eff - 0.4)
        rock_obstacles.append((bx, by, rad * 1.18, top_z))
        rock_items.append({
            "name": f"reef2_{bname}",
            "vis": f"reef2/mesh/{bname}.obj",
            "phy": f"reef2/mesh/{bname}_phy.obj",
            "look": "reef2_rock",
            "xyz": (bx, by, base_z),
            "rpy": (0.0, 0.0, 0.0),
            "height_m": h_eff,
            "vis_tris": nvis,
            "phy_tris": nphy,
        })

    # Swim-through coral arch / shallow cave:
    # Build arch in local Blender space (span along local X, tunnel passage along local Y!)
    ax, ay, ayaw, span, arch_h = ARCH_SPEC
    abase_z = terrain_depth_ned(ax, ay) + 0.35
    arch_lobes = []
    # Left & right pillars + arched roof leaving clear inner opening: width >= 4.4 m, height >= 3.2 m!
    for sgn in (-1.0, 1.0):
        px = sgn * (span * 0.5 + 1.15)
        arch_lobes.append((px, 0.0, 0.2, 1.75, 2.35, 1.8))
        arch_lobes.append((px * 0.96, 0.1, 1.8, 1.45, 2.10, 1.5))
        arch_lobes.append((px * 0.86, -0.1, 3.1, 1.40, 2.05, 1.2))
    # Bridge roof spanning across the opening at z = arch_h + 0.65 (clear headroom >= 3.2 m!)
    for t in np.linspace(-0.78, 0.78, 7):
        rx = float(t) * (span * 0.5 + 0.55)
        rz = (arch_h + 0.75) - 0.55 * (float(t) ** 2)
        arch_lobes.append((rx, 0.0, rz, 1.35, 2.15, 0.95))

    aobj, avis_me, aphy_me = build_voxel_rock_mesh(
        "coral_arch", arch_lobes, voxel_size=0.20, vis_ratio=0.40, phy_ratio=0.09, seed=seed + 909, collection=coll_rocks
    )
    aobj.location = (ax, -ay, -abase_z)
    aobj.rotation_euler = (0.0, 0.0, -ayaw)

    avis_path = MESH_DIR / "coral_arch.obj"
    aphy_path = MESH_DIR / "coral_arch_phy.obj"
    _, nvis_a = write_blender_mesh_obj_ned(avis_me, avis_path, uv_scale=0.22)
    _, nphy_a = write_blender_mesh_obj_ned(aphy_me, aphy_path, uv_scale=0.22)
    total_vis_tris += nvis_a

    # Transform arch triangles into NED world space including yaw
    ca, sa = math.cos(ayaw), math.sin(ayaw)
    for cn, nn, area in extract_surface_triangles_ned(avis_me, (0.0, 0.0, 0.0)):
        wx = ax + cn[0] * ca - cn[1] * sa
        wy = ay + cn[0] * sa + cn[1] * ca
        wz = abase_z + cn[2]
        wnx = nn[0] * ca - nn[1] * sa
        wny = nn[0] * sa + nn[1] * ca
        rock_tris.append((np.array([wx, wy, wz]), np.array([wnx, wny, nn[2]]), area))

    bpy.data.meshes.remove(avis_me)
    bpy.data.meshes.remove(aphy_me)
    rock_obstacles.append((ax, ay, span * 0.85, max(2.2, abase_z - arch_h - 1.8)))
    rock_items.append({
        "name": "reef2_coral_arch",
        "vis": "reef2/mesh/coral_arch.obj",
        "phy": "reef2/mesh/coral_arch_phy.obj",
        "look": "reef2_rock",
        "xyz": (ax, ay, abase_z),
        "rpy": (0.0, 0.0, ayaw),
        "height_m": arch_h + 1.5,
        "vis_tris": nvis_a,
        "phy_tris": nphy_a,
    })

    return rock_items, rock_tris, rock_obstacles, total_vis_tris


def generate_terrain_tiles(coll_terrain):
    """Generate 120x80 m sloped terrain split into 3x2 tiles (rock + sand meshes) + low-poly *_phy.obj."""
    tx_n, ty_n = 3, 2
    dx_tile = (X_MAX - X_MIN) / tx_n
    dy_tile = (Y_MAX - Y_MIN) / ty_n
    sub_x, sub_y = 64, 64      # visual resolution per tile (~0.62 m spacing -> ~49k tris total across 6 tiles)
    phy_x, phy_y = 26, 26      # collision resolution per tile (1352 tris <= 3000!)

    terrain_items = []
    terrain_rock_tris = []
    sand_faces = 0
    total_faces = 0
    vis_tris_sum = 0
    slope_samples = []

    for ix in range(tx_n):
        for iy in range(ty_n):
            x0 = X_MIN + ix * dx_tile
            x1 = x0 + dx_tile
            y0 = Y_MIN + iy * dy_tile
            y1 = y0 + dy_tile
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

            mb_rock = MeshBuilder()
            mb_sand = MeshBuilder()
            xs = np.linspace(x0, x1, sub_x + 1)
            ys = np.linspace(y0, y1, sub_y + 1)
            zs = np.zeros((sub_x + 1, sub_y + 1), dtype=np.float64)
            for i, x in enumerate(xs):
                for j, y in enumerate(ys):
                    zs[i, j] = terrain_depth_ned(float(x), float(y))

            def add_quad_to(mb, i, j):
                pts = [
                    (xs[i], ys[j], zs[i, j]),
                    (xs[i + 1], ys[j], zs[i + 1, j]),
                    (xs[i + 1], ys[j + 1], zs[i + 1, j + 1]),
                    (xs[i], ys[j + 1], zs[i, j + 1]),
                ]
                # Blender local coords: (x - cx, -(y - cy), -z) so NED world_transform is (cx, cy, 0).
                # Reverse winding [0, 3, 2, 1] so surface normal points +Z in Blender (= -Z UP into water in NED)!
                vs = [mb.vert((px - cx, -(py - cy), -pz), (px * 0.14, py * 0.14)) for (px, py, pz) in pts]
                mb.face([vs[0], vs[3], vs[2], vs[1]])

            for i in range(sub_x):
                for j in range(sub_y):
                    mx = 0.5 * (xs[i] + xs[i + 1])
                    my = 0.5 * (ys[j] + ys[j + 1])
                    mz = 0.25 * (zs[i, j] + zs[i + 1, j] + zs[i + 1, j + 1] + zs[i, j + 1])
                    slp = terrain_slope_deg(float(mx), float(my))
                    slope_samples.append(slp)
                    total_faces += 1
                    if is_sand_patch(float(mx), float(my), float(mz), slp):
                        add_quad_to(mb_sand, i, j)
                        sand_faces += 1
                    else:
                        add_quad_to(mb_rock, i, j)
                        # Approximate surface normal in NED for coral placement
                        dzdx = (zs[i + 1, j] - zs[i, j]) / (xs[i + 1] - xs[i])
                        dzdy = (zs[i, j + 1] - zs[i, j]) / (ys[j + 1] - ys[j])
                        # Normal pointing UP into water (negative NED Z)
                        nn = np.array([dzdx, dzdy, -1.0], dtype=np.float64)
                        nn /= np.linalg.norm(nn)
                        area = float((xs[i + 1] - xs[i]) * (ys[j + 1] - ys[j]) / max(0.25, abs(nn[2])))
                        terrain_rock_tris.append((np.array([mx, my, mz], dtype=np.float64), nn, area))

            # Simplified collision tile (whole tile heightfield)
            mb_phy = MeshBuilder()
            pxs = np.linspace(x0, x1, phy_x + 1)
            pys = np.linspace(y0, y1, phy_y + 1)
            pverts = [[mb_phy.vert((float(x) - cx, -(float(y) - cy), -terrain_depth_ned(float(x), float(y))))
                       for y in pys] for x in pxs]
            for i in range(phy_x):
                for j in range(phy_y):
                    mb_phy.face([pverts[i][j], pverts[i][j + 1], pverts[i + 1][j + 1], pverts[i + 1][j]])
            mb_phy.finish()
            phy_name = f"terrain_t{ix}_{iy}_phy.obj"
            _, nphy = mb_phy.write_obj(MESH_DIR / phy_name)

            # Rock visual mesh (uses full tile phy mesh)
            mb_rock.finish()
            if len(mb_rock.bm.faces) > 0:
                rname = f"terrain_rock_t{ix}_{iy}"
                _, nvis = mb_rock.write_obj(MESH_DIR / f"{rname}.obj")
                vis_tris_sum += nvis
                mb_rock.to_blender_object(rname, coll_terrain, loc=(cx, -cy, 0.0))
                terrain_items.append({
                    "name": f"reef2_{rname}",
                    "vis": f"reef2/mesh/{rname}.obj",
                    "phy": f"reef2/mesh/{phy_name}",
                    "look": "reef2_rock",
                    "xyz": (cx, cy, 0.0),
                    "rpy": (0.0, 0.0, 0.0),
                    "vis_tris": nvis,
                    "phy_tris": nphy,
                })
            mb_rock.bm.free()

            # Sand visual mesh (uses tiny buried phy box since rock tile already carries full tile collision)
            mb_sand.finish()
            if len(mb_sand.bm.faces) > 0:
                sname = f"terrain_sand_t{ix}_{iy}"
                _, nvis_s = mb_sand.write_obj(MESH_DIR / f"{sname}.obj")
                vis_tris_sum += nvis_s
                mb_sand.to_blender_object(sname, coll_terrain, loc=(cx, -cy, 0.0))
                terrain_items.append({
                    "name": f"reef2_{sname}",
                    "vis": f"reef2/mesh/{sname}.obj",
                    "phy": "reef2/mesh/tiny_box_phy.obj",
                    "look": "reef2_sand",
                    "xyz": (cx, cy, 0.0),
                    "rpy": (0.0, 0.0, 0.0),
                    "vis_tris": nvis_s,
                    "phy_tris": 12,
                })
            mb_sand.bm.free()
            mb_phy.bm.free()

    sand_pct = 100.0 * sand_faces / max(1, total_faces)
    max_slope = max(slope_samples) if slope_samples else 0.0
    p90_slope = float(np.percentile(slope_samples, 90)) if slope_samples else 0.0
    return terrain_items, terrain_rock_tris, vis_tris_sum, sand_pct, p90_slope, max_slope


# ---------------------------------------------------------------------------
# 2.4 Continuously Curved 3D Pipeline (150-250 m, no straight > 6 m, 3 free-spans, 2 buried)
# ---------------------------------------------------------------------------

def build_curved_pipeline(seed: int, rock_obstacles, coll_pipe):
    """Generate a smooth 3D spline pipeline (170-200 m, no straight > 6 m, R_min >= 3.5 m, 2-3 free-spans 4-10 m, 2 buried)."""
    # Arc-length heading-integrated S-curve: kappa_xy(s) = k_max * tanh(3.2 * sin(2*pi*s/P))
    # Guarantees constant smooth curving (R_min >= 5 m, max straight run < 2.5 m) inside reef bounds!
    L_target = 176.0
    ds_int = 0.25
    n_raw = int(L_target / ds_int) + 1
    k_max = 0.145
    period = 50.0
    psis = [0.0]
    for i in range(1, n_raw):
        s_val = i * ds_int
        kap = k_max * math.tanh(3.2 * math.sin(2.0 * math.pi * s_val / period))
        psis.append(psis[-1] + kap * ds_int)
    mean_psi = sum(psis) / len(psis)
    psi0 = 0.10 - mean_psi

    raw_xy = []
    px, py = 3.5, -5.5
    raw_xy.append(np.array([px, py], dtype=np.float64))
    for i in range(1, n_raw):
        ang = psi0 + psis[i]
        px += math.cos(ang) * ds_int
        py += math.sin(ang) * ds_int
        raw_xy.append(np.array([px, py], dtype=np.float64))
    raw_xy = np.array(raw_xy)

    # Gentle Gaussian repulsion around rock obstacles (bommies & arch) so pipe winds around rocks smoothly
    for _ in range(10):
        for i in range(4, n_raw - 4):
            p = raw_xy[i]
            for ox, oy, orad, _ in rock_obstacles:
                dx, dy = p[0] - ox, p[1] - oy
                d = math.hypot(dx, dy)
                min_d = orad + 1.8
                if 1e-4 < d < min_d:
                    frac = (min_d - d) / min_d
                    push = frac * frac * 0.55
                    raw_xy[i, 0] += (dx / d) * push
                    raw_xy[i, 1] += (dy / d) * push
        sm = raw_xy.copy()
        sm[1:-1] = 0.25 * raw_xy[:-2] + 0.50 * raw_xy[1:-1] + 0.25 * raw_xy[2:]
        raw_xy = sm

    # Uniform 0.5 m arc-length resample in XY first, then apply linear-extrapolated Gaussian filter for C2 smoothness
    seg2d = np.linalg.norm(np.diff(raw_xy, axis=0), axis=1)
    s2d = np.concatenate([[0.0], np.cumsum(seg2d)])
    n_u = int(math.floor(s2d[-1] / 0.5)) + 1
    su2 = np.linspace(0.0, float(s2d[-1]), n_u)
    xy = np.column_stack([np.interp(su2, s2d, raw_xy[:, 0]), np.interp(su2, s2d, raw_xy[:, 1])])

    def gauss_smooth_1d(arr, sigma_pts):
        rad = max(2, int(round(3.0 * sigma_pts)))
        kx = np.arange(-rad, rad + 1, dtype=np.float64)
        ker = np.exp(-0.5 * (kx / sigma_pts) ** 2)
        ker /= ker.sum()
        # Linear tangent extrapolation at boundaries (avoids edge-padding artificial kinks!)
        d0 = arr[1] - arr[0]
        d1 = arr[-1] - arr[-2]
        left = arr[0] - d0 * np.arange(rad, 0, -1, dtype=np.float64)
        right = arr[-1] + d1 * np.arange(1, rad + 1, dtype=np.float64)
        pad = np.concatenate([left, arr, right])
        return np.convolve(pad, ker, mode="valid")

    xy[:, 0] = gauss_smooth_1d(xy[:, 0], 5.5)
    xy[:, 1] = gauss_smooth_1d(xy[:, 1], 5.5)

    # Recompute terrain depth along smoothed XY
    ground_z_0 = np.array([terrain_depth_ned(float(p[0]), float(p[1])) for p in xy], dtype=np.float64)
    # Hug seabed closely: center 0.22 m above seabed (in NED, smaller Z = higher)
    pipe_z = ground_z_0 - 0.22

    # Bridge the 3 canyons cleanly with spans strictly 5-9 m long (gap 1.2-2.4 m below pipe!)
    for cx, cy, hw, _, ang in CANYONS:
        u_vals = (xy[:, 0] - cx) * math.cos(ang) + (xy[:, 1] - cy) * math.sin(ang)
        v_vals = -(xy[:, 0] - cx) * math.sin(ang) + (xy[:, 1] - cy) * math.cos(ang)
        inside = (np.abs(u_vals) < hw * 1.10) & (np.abs(v_vals) < 26.0)
        idxs = np.where(inside)[0]
        if len(idxs) >= 5:
            splits = np.where(np.diff(idxs) > 4)[0] + 1
            for grp in np.split(idxs, splits):
                if len(grp) < 5:
                    continue
                mid_i = int(grp[len(grp) // 2])
                half_span = min(9, max(6, len(grp) // 2 + 2))
                i0 = max(2, mid_i - half_span)
                i1 = min(len(xy) - 3, mid_i + half_span)
                z0, z1 = pipe_z[i0], pipe_z[i1]
                for k in range(i0, i1 + 1):
                    frac = (k - i0) / max(1, i1 - i0)
                    z_bridge = z0 * (1.0 - frac) + z1 * frac - 0.18 * math.sin(math.pi * frac)
                    pipe_z[k] = min(pipe_z[k], z_bridge)

    # 2 partially buried sand sections (each ~7-8 m long, pipe center sinks 0.14 m below ground)
    for frac0, frac1 in [(0.34, 0.39), (0.66, 0.71)]:
        i0 = int(frac0 * len(xy))
        i1 = int(frac1 * len(xy))
        for k in range(i0, i1 + 1):
            blend = math.sin(math.pi * (k - i0) / max(1, i1 - i0)) ** 0.55
            pipe_z[k] = pipe_z[k] * (1.0 - blend) + (ground_z_0[k] + 0.14) * blend

    # Smooth pipe_z to keep vertical curvature gentle (R_min >= 4 m) while preserving free-spans
    pipe_z = gauss_smooth_1d(pipe_z, 4.2)

    pts3d_raw = np.column_stack([xy, pipe_z])
    ds_raw = np.linalg.norm(np.diff(pts3d_raw, axis=0), axis=1)
    s_raw = np.concatenate([[0.0], np.cumsum(ds_raw)])
    total_len = float(s_raw[-1])
    n_s = int(math.floor(total_len / 0.5)) + 1
    s_u = np.linspace(0.0, total_len, n_s)
    pts = np.column_stack([
        gauss_smooth_1d(np.interp(s_u, s_raw, pts3d_raw[:, 0]), 3.5),
        gauss_smooth_1d(np.interp(s_u, s_raw, pts3d_raw[:, 1]), 3.5),
        gauss_smooth_1d(np.interp(s_u, s_raw, pts3d_raw[:, 2]), 3.5),
    ])
    ds_f = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s_u = np.concatenate([[0.0], np.cumsum(ds_f)])
    total_len = float(s_u[-1])

    # Measure curvature, minimum turning radius, max straight run, free-spans, buried spans
    # Curvature kappa = |r' x r''| / |r'|^3 with step h = 0.5 m
    dr = np.gradient(pts, s_u, axis=0)
    d2r = np.gradient(dr, s_u, axis=0)
    cross = np.cross(dr, d2r)
    speed = np.linalg.norm(dr, axis=1)
    kappa = np.linalg.norm(cross, axis=1) / np.maximum(speed ** 3, 1e-6)
    # Exclude 2 boundary points from numerical gradient edge
    kappa_in = kappa[2:-2]
    r_min = float(1.0 / max(1e-6, float(np.max(kappa_in))))
    # Straight run defined as consecutive arc where kappa < 0.015 m^-1 (radius > 66 m)
    straight_mask = kappa < 0.015
    max_straight = 0.0
    cur_run = 0.0
    for i in range(1, len(straight_mask)):
        if straight_mask[i]:
            cur_run += float(s_u[i] - s_u[i - 1])
            max_straight = max(max_straight, cur_run)
        else:
            cur_run = 0.0

    # Measure ground clearance (bottom of pipe = pipe_z + 0.25 vs ground_z)
    ground_z_u = np.array([terrain_depth_ned(float(p[0]), float(p[1])) for p in pts], dtype=np.float64)
    # Positive gap_below means pipe bottom hangs above seabed (free-span)
    gap_below = ground_z_u - (pts[:, 2] + 0.25)
    freespans = []
    in_fs = False
    fs_start = 0
    for i, g in enumerate(gap_below):
        if g > 0.35 and not in_fs:
            in_fs = True
            fs_start = i
        elif (g <= 0.35 or i == len(gap_below) - 1) and in_fs:
            in_fs = False
            fs_len = float(s_u[i] - s_u[fs_start])
            if fs_len >= 3.0:
                freespans.append((fs_start, i, fs_len, float(np.max(gap_below[fs_start : i + 1]))))

    buried_spans = []
    in_bu = False
    bu_start = 0
    for i, g in enumerate(gap_below):
        if g < -0.22 and not in_bu:
            in_bu = True
            bu_start = i
        elif (g >= -0.22 or i == len(gap_below) - 1) and in_bu:
            in_bu = False
            bu_len = float(s_u[i] - s_u[bu_start])
            if bu_len >= 2.5:
                buried_spans.append((bu_start, i, bu_len))

    # Build ~5.5 m OBJ pipe segments (diameter 0.50 m -> radius 0.25 m)
    seg_len_target = 5.5
    n_segs = max(1, int(round(total_len / seg_len_target)))
    pipe_items = []
    pipe_tris = 0
    pipe_r = 0.25
    ring_seg = 18

    # Collect flange / anode / concrete support meshes (grouped cleanly so total static entities stay low)
    mb_flanges = MeshBuilder()
    mb_anodes = MeshBuilder()
    mb_supports = MeshBuilder()

    for si in range(n_segs):
        s0 = total_len * si / n_segs
        s1 = total_len * (si + 1) / n_segs
        i0 = int(np.searchsorted(s_u, s0))
        i1 = min(len(pts) - 1, int(np.searchsorted(s_u, s1)))
        if i1 <= i0:
            continue
        sub_pts = pts[i0 : i1 + 1]
        sub_s = s_u[i0 : i1 + 1]
        # Convert NED -> local Blender centered at segment midpoint
        mid = np.mean(sub_pts, axis=0)
        b_pts = [Vector((p[0] - mid[0], -(p[1] - mid[1]), -(p[2] - mid[2]))) for p in sub_pts]

        mb = MeshBuilder()
        mb.tube(
            b_pts,
            [pipe_r] * len(b_pts),
            ring_seg,
            lambda _p, idx, k, seg: ((sub_s[idx] - sub_s[0]) * 0.5, k / float(seg)),
            cap=(si == 0 or si == n_segs - 1),
        )
        mb.finish()
        pname = f"pipe_seg_{si:02d}"
        _, nvis = mb.write_obj(MESH_DIR / f"{pname}.obj")
        pipe_tris += nvis
        mb.to_blender_object(pname, coll_pipe, loc=(mid[0], -mid[1], -mid[2]))
        mb.bm.free()

        # Simplified 8-sided collision tube
        mbp = MeshBuilder()
        step_p = max(1, len(b_pts) // 4)
        p_sub = b_pts[::step_p]
        if p_sub[-1] != b_pts[-1]:
            p_sub.append(b_pts[-1])
        mbp.tube(p_sub, [pipe_r * 1.04] * len(p_sub), 8, lambda _p, _i, _k, _s: (0.0, 0.0), cap=True)
        mbp.finish()
        _, nphy = mbp.write_obj(MESH_DIR / f"{pname}_phy.obj")
        mbp.bm.free()

        pipe_items.append({
            "name": f"reef2_{pname}",
            "vis": f"reef2/mesh/{pname}.obj",
            "phy": f"reef2/mesh/{pname}_phy.obj",
            "look": "reef2_pipe",
            "xyz": (float(mid[0]), float(mid[1]), float(mid[2])),
            "rpy": (0.0, 0.0, 0.0),
            "vis_tris": nvis,
            "phy_tris": nphy,
        })

    # Add flange collars every ~11 m + sacrificial anodes every ~18 m into grouped meshes
    def add_ring_at(mb_target, idx, radius, half_len):
        p = pts[idx]
        tvec = dr[idx]
        tvec = tvec / (np.linalg.norm(tvec) + 1e-8)
        p0 = p - tvec * half_len
        p1 = p + tvec * half_len
        bp0 = Vector((p0[0], -p0[1], -p0[2]))
        bp1 = Vector((p1[0], -p1[1], -p1[2]))
        mb_target.tube([bp0, bp1], [radius, radius], 14, lambda _p, i, k, s: (i * 0.5, k / float(s)), cap=True)

    for s_f in np.arange(11.0, total_len - 4.0, 11.0):
        idx = int(np.searchsorted(s_u, s_f))
        add_ring_at(mb_flanges, min(idx, len(pts) - 2), pipe_r + 0.09, 0.14)

    for s_a in np.arange(16.0, total_len - 4.0, 18.0):
        idx = int(np.searchsorted(s_u, s_a))
        add_ring_at(mb_anodes, min(idx, len(pts) - 2), pipe_r + 0.055, 0.30)

    # Add concrete saddle supports at both ends of each free-span!
    for (fs0, fs1, _flen, _maxg) in freespans:
        for idx in (max(1, fs0 - 1), min(len(pts) - 2, fs1 + 1)):
            p = pts[idx]
            gz = ground_z_u[idx] + 0.35
            tvec = dr[idx]
            yaw = math.atan2(tvec[1], tvec[0])
            ca, sa = math.cos(yaw), math.sin(yaw)
            # Box saddle beneath pipe down to seabed
            w_s, l_s = 0.72, 0.55
            z_top = p[2] + 0.12
            z_bot = max(z_top + 0.45, gz)
            corners_local = [
                (-l_s, -w_s, z_top), (l_s, -w_s, z_top), (l_s, w_s, z_top), (-l_s, w_s, z_top),
                (-l_s * 1.15, -w_s * 1.25, z_bot), (l_s * 1.15, -w_s * 1.25, z_bot),
                (l_s * 1.15, w_s * 1.25, z_bot), (-l_s * 1.15, w_s * 1.25, z_bot),
            ]
            vs = []
            for lx, ly, lz in corners_local:
                wx = p[0] + lx * ca - ly * sa
                wy = p[1] + lx * sa + ly * ca
                vs.append(mb_supports.vert((wx, -wy, -lz), (lx + 0.5, lz * 0.5)))
            for q in [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]:
                mb_supports.face([vs[k] for k in q])

    for acc_name, mb_acc, look_name in [
        ("pipe_flanges", mb_flanges, "reef2_pipe_support"),
        ("pipe_anodes", mb_anodes, "reef2_anode"),
        ("pipe_supports", mb_supports, "reef2_pipe_support"),
    ]:
        mb_acc.finish()
        if len(mb_acc.bm.faces) > 0:
            _, nv_a = mb_acc.write_obj(MESH_DIR / f"{acc_name}.obj")
            pipe_tris += nv_a
            mb_acc.to_blender_object(acc_name, coll_pipe)
            pipe_items.append({
                "name": f"reef2_{acc_name}",
                "vis": f"reef2/mesh/{acc_name}.obj",
                "phy": "reef2/mesh/tiny_box_phy.obj",
                "look": look_name,
                "xyz": (0.0, 0.0, 0.0),
                "rpy": (0.0, 0.0, 0.0),
                "vis_tris": nv_a,
                "phy_tris": 12,
            })
        mb_acc.bm.free()

    # Export config/reef2_waypoints.csv (every 2 m, z = pipe_top - 1.2 m, i.e., 1.2 m above pipe top)
    wp_lines = ["s_m,x,y,z,yaw_rad,tag\n"]
    s_wp = 0.0
    while s_wp <= total_len:
        idx = min(len(pts) - 1, int(np.searchsorted(s_u, s_wp)))
        p = pts[idx]
        tvec = dr[idx]
        yaw = math.atan2(float(tvec[1]), float(tvec[0]))
        z_wp = float(p[2] - pipe_r - 1.2)
        z_wp = max(1.5, z_wp)
        tag = "reef2:slope"
        for k, (f0, f1, _, _) in enumerate(freespans):
            if f0 <= idx <= f1:
                tag = f"reef2:freespan_{k + 1}"
        for k, (b0, b1, _) in enumerate(buried_spans):
            if b0 <= idx <= b1:
                tag = f"reef2:buried_{k + 1}"
        wp_lines.append(f"{s_wp:.3f},{p[0]:.4f},{p[1]:.4f},{z_wp:.4f},{yaw:.5f},{tag}\n")
        s_wp += 2.0
    (CFG_DIR / "reef2_waypoints.csv").write_text("".join(wp_lines), encoding="utf-8")

    # Robot start pose: at s = 2.0 m, 1.35 m above pipe top, facing down the curved pipe & coral crest
    i_st = min(len(pts) - 1, int(np.searchsorted(s_u, 2.0)))
    p_st = pts[i_st]
    yaw_st = math.atan2(float(dr[i_st, 1]), float(dr[i_st, 0]))
    robot_start = (float(p_st[0]), float(p_st[1]), max(1.8, float(p_st[2] - pipe_r - 1.35)), yaw_st)

    pipe_stats = {
        "length_m": total_len,
        "max_straight_m": max_straight,
        "min_radius_m": r_min,
        "depth_start_m": float(pts[0, 2]),
        "depth_end_m": float(pts[-1, 2]),
        "depth_delta_m": float(pts[-1, 2] - pts[0, 2]),
        "freespan_count": len(freespans),
        "freespan_lengths_m": [round(x[2], 2) for x in freespans],
        "freespan_gaps_m": [round(x[3], 2) for x in freespans],
        "freespan_midpoints": [tuple(float(v) for v in pts[(x[0] + x[1]) // 2]) for x in freespans],
        "buried_count": len(buried_spans),
        "buried_lengths_m": [round(x[2], 2) for x in buried_spans],
        "tris": pipe_tris,
    }
    return pipe_items, pts, robot_start, pipe_stats


# ---------------------------------------------------------------------------
# 2.2 Dense Coral Carpet: 10 Coral Types x 3 Shape Variants -> Spatial Cell Merging
# ---------------------------------------------------------------------------

def atlas_uv(tile_idx: int, u: float, v: float):
    r, c = divmod(tile_idx % 16, 4)
    # Inset slightly to avoid mipmap bleed across atlas tiles
    uu = (c + 0.04 + 0.92 * max(0.0, min(1.0, u))) * 0.25
    vv = (3 - r + 0.04 + 0.92 * max(0.0, min(1.0, v))) * 0.25
    return (uu, vv)


def build_coral_prototype(kind: str, variant: int):
    """Return (verts_local, uvs_unit, tris) for 10 coral/sponge types x 3 shape variants (Blender Z-up)."""
    rng = random.Random(1000 + hash((kind, variant)) % 99991)
    # Deterministic seed (avoid Python's randomized hash()!)
    kind_idx = [
        "staghorn", "table", "brain", "tube", "fan",
        "anemone", "soft_tree", "plate_tier", "cauliflower", "barrel_sponge",
    ].index(kind)
    rng = random.Random(4200 + kind_idx * 100 + variant * 17)
    mb = MeshBuilder()

    if kind == "staghorn":
        # Branching Y-shaped antlers
        n_main = 5 + variant
        for k in range(n_main):
            ang = 2.0 * math.pi * k / n_main + rng.uniform(-0.25, 0.25)
            tilt = rng.uniform(0.32, 0.72)
            L = rng.uniform(0.65, 1.05)
            p0 = Vector((0.0, 0.0, 0.0))
            p1 = Vector((math.cos(ang) * math.sin(tilt) * L * 0.52, math.sin(ang) * math.sin(tilt) * L * 0.52, math.cos(tilt) * L * 0.55))
            p2 = p1 + Vector((math.cos(ang) * 0.35, math.sin(ang) * 0.35, 0.45)) * L * 0.55
            mb.tube([p0, p1, p2], [0.065, 0.045, 0.015], 5, lambda _p, i, j, s: (j / s, i / 2.0), cap=True)
            # Fork sub-branch
            ang2 = ang + rng.choice((-0.65, 0.65))
            p3 = p1 + Vector((math.cos(ang2) * 0.38, math.sin(ang2) * 0.38, 0.40)) * L * 0.45
            mb.tube([p1, p3], [0.038, 0.014], 5, lambda _p, i, j, s: (j / s, 0.5 + 0.5 * i), cap=True)

    elif kind == "table":
        # Broad terraced table coral on short stalk
        tiers = 1 + (variant % 2)
        for ti in range(tiers):
            z_base = ti * 0.22
            rad = (0.72 - ti * 0.18) * (0.9 + 0.12 * variant)
            mb.tube([Vector((0, 0, z_base)), Vector((0, 0, z_base + 0.24))], [0.16, 0.22], 6,
                    lambda _p, i, j, s: (j / s, i * 0.3), cap=False)
            c_top = mb.vert((0, 0, z_base + 0.31), (0.5, 0.95))
            c_bot = mb.vert((0, 0, z_base + 0.22), (0.5, 0.15))
            segs = 11
            rim_t, rim_b = [], []
            for k in range(segs):
                a = 2.0 * math.pi * k / segs
                rr = rad * (0.86 + 0.18 * math.sin(3 * a + variant * 1.3))
                dz = 0.04 * math.sin(4 * a + ti)
                rim_t.append(mb.vert((rr * math.cos(a), rr * math.sin(a), z_base + 0.29 + dz), (k / segs, 0.92)))
                rim_b.append(mb.vert((rr * 0.94 * math.cos(a), rr * 0.94 * math.sin(a), z_base + 0.22 + dz), (k / segs, 0.30)))
            for k in range(segs):
                nk = (k + 1) % segs
                mb.face([c_top, rim_t[k], rim_t[nk]])
                mb.face([c_bot, rim_b[nk], rim_b[k]])
                mb.face([rim_b[k], rim_b[nk], rim_t[nk], rim_t[k]])

    elif kind == "brain":
        # Domed grooved brain coral boulder
        ret = bmesh.ops.create_icosphere(mb.bm, subdivisions=2, radius=0.48)
        for v in ret["verts"]:
            p = v.co
            a = math.atan2(p.y, p.x)
            r = math.hypot(p.x, p.y)
            groove = 1.0 + 0.09 * math.sin(8 * a + 6 * p.z + variant) * math.cos(7 * p.z)
            z = max(-0.08, (p.z + 0.36) * 0.72) * groove
            v.co = Vector((p.x * (1.05 + 0.1 * variant) * groove, p.y * 0.98 * groove, z))
            mb.uv[v] = ((a / (2 * math.pi)) % 1.0, min(1.0, max(0.0, z / 0.65)))

    elif kind == "tube":
        # Cluster of 5-7 flared hollow organ-pipe tubes
        n_t = 5 + variant
        for k in range(n_t):
            ang = 2.0 * math.pi * k / n_t + rng.uniform(-0.2, 0.2)
            rr = 0.0 if k == 0 else rng.uniform(0.14, 0.26)
            h = rng.uniform(0.42, 0.85)
            lean = rng.uniform(0.08, 0.24)
            p0 = Vector((rr * math.cos(ang), rr * math.sin(ang), 0.0))
            p1 = p0 + Vector((math.cos(ang) * lean * 0.5, math.sin(ang) * lean * 0.5, h * 0.55))
            p2 = p0 + Vector((math.cos(ang) * lean, math.sin(ang) * lean, h))
            mb.tube([p0, p1, p2], [0.06, 0.075, 0.095], 6, lambda _p, i, j, s: (j / s, i / 2.0), cap=False)

    elif kind == "fan":
        # Gorgonian sea fan (broad organic fan blade with ribs, two-sided)
        segs_u, segs_v = 7, 5
        grid = []
        w_fan = 0.75 + 0.12 * variant
        h_fan = 0.88 + 0.10 * variant
        for iv in range(segs_v + 1):
            tv = iv / segs_v
            row = []
            for iu in range(segs_u + 1):
                tu = iu / segs_u - 0.5
                spread = w_fan * (0.14 + 0.86 * (tv ** 0.65))
                x = tu * spread
                y = 0.12 * math.sin(tu * 5.0 + variant) * tv
                z = tv * h_fan * (1.0 - 0.32 * tu * tu)
                row.append(mb.vert((x, y, z), (iu / segs_u, tv)))
            grid.append(row)
        for iv in range(segs_v):
            for iu in range(segs_u):
                mb.face([grid[iv][iu], grid[iv][iu + 1], grid[iv + 1][iu + 1], grid[iv + 1][iu]], two_sided=True)

    elif kind == "anemone":
        # Thick fleshy base + 14 swaying tentacles
        mb.tube([Vector((0, 0, 0)), Vector((0, 0, 0.18))], [0.24, 0.30], 8, lambda _p, i, j, s: (j / s, i * 0.25), cap=True)
        n_tent = 12 + variant * 2
        for k in range(n_tent):
            a = 2.0 * math.pi * k / n_tent
            r0 = 0.12 if k % 2 == 0 else 0.22
            h = rng.uniform(0.28, 0.48)
            p0 = Vector((r0 * math.cos(a), r0 * math.sin(a), 0.15))
            p1 = Vector(((r0 + 0.14) * math.cos(a), (r0 + 0.14) * math.sin(a), 0.15 + h * 0.65))
            p2 = Vector(((r0 + 0.22) * math.cos(a + 0.25), (r0 + 0.22) * math.sin(a + 0.25), 0.15 + h))
            mb.tube([p0, p1, p2], [0.035, 0.025, 0.012], 4, lambda _p, i, j, s: (j / s, 0.35 + 0.32 * i), cap=True)

    elif kind == "soft_tree":
        # Bushy soft coral tree (thick trunk + 6 puffy crown lobes)
        mb.tube([Vector((0, 0, 0)), Vector((0.04, -0.02, 0.34))], [0.11, 0.075], 6, lambda _p, i, j, s: (j / s, i * 0.35), cap=True)
        for k in range(5 + variant):
            a = 2.0 * math.pi * k / (5 + variant) + variant * 0.4
            rr = 0.18 if k > 0 else 0.04
            cz = 0.44 + (0.14 if k == 0 else rng.uniform(-0.04, 0.10))
            rad_lobe = 0.17 + 0.02 * (k % 2)
            ret = bmesh.ops.create_icosphere(mb.bm, subdivisions=1, radius=rad_lobe)
            for v in ret["verts"]:
                lx, ly, lz = v.co.x, v.co.y, v.co.z
                v.co = Vector((lx + rr * math.cos(a), ly + rr * math.sin(a), lz + cz))
                mb.uv[v] = (
                    max(0.05, min(0.95, 0.5 + lx / (2.4 * rad_lobe))),
                    max(0.05, min(0.95, 0.5 + (ly + 0.35 * lz) / (2.8 * rad_lobe))),
                )

    elif kind == "plate_tier":
        # Overlapping tiered shelf plates (Montipora / lettuce coral)
        for ti in range(3 + (variant % 2)):
            z0 = 0.08 + ti * 0.15
            ang0 = ti * 1.9 + variant
            ox, oy = 0.14 * math.cos(ang0), 0.14 * math.sin(ang0)
            rad = 0.44 - ti * 0.06
            c = mb.vert((ox, oy, z0 + 0.03), (0.5, 0.65 + ti * 0.08))
            rim = []
            for k in range(9):
                a = 2.0 * math.pi * k / 9
                rr = rad * (0.85 + 0.2 * math.sin(3 * a + ti))
                rim.append(mb.vert((ox + rr * math.cos(a), oy + rr * math.sin(a), z0 + 0.05 * math.sin(2 * a)),
                                   (k / 9.0, 0.85 + 0.04 * ti)))
            for k in range(9):
                mb.face([c, rim[k], rim[(k + 1) % 9]], two_sided=True)

    elif kind == "cauliflower":
        # Dense short knobby Pocillopora cauliflower mound
        for k in range(7 + variant * 2):
            a = 2.0 * math.pi * k / (7 + variant * 2)
            rr = 0.0 if k == 0 else (0.16 if k % 2 == 0 else 0.28)
            h = 0.34 if k == 0 else rng.uniform(0.20, 0.32)
            ret = bmesh.ops.create_icosphere(mb.bm, subdivisions=1, radius=0.14)
            for v in ret["verts"]:
                lx, ly, lz = v.co.x, v.co.y, v.co.z
                v.co = Vector((lx * 1.1 + rr * math.cos(a), ly * 1.1 + rr * math.sin(a), max(0.0, lz * 1.2 + h * 0.6)))
                mb.uv[v] = (
                    max(0.05, min(0.95, 0.5 + lx / 0.34)),
                    max(0.05, min(0.95, 0.5 + (ly + 0.35 * lz) / 0.38)),
                )

    elif kind == "barrel_sponge":
        # Ribbed barrel sponge with hollow top crater
        segs = 10
        levels = [(0.0, 0.32), (0.28, 0.42), (0.58, 0.40), (0.80, 0.34)]
        rings = []
        for lv_i, (z, r) in enumerate(levels):
            ring = []
            for k in range(segs):
                a = 2.0 * math.pi * k / segs
                rib = 1.0 + 0.08 * math.cos((5 + variant) * a)
                ring.append(mb.vert((r * rib * math.cos(a), r * rib * math.sin(a), z), (k / segs, lv_i / 3.0)))
            rings.append(ring)
        for r0, r1 in zip(rings, rings[1:]):
            for k in range(segs):
                nk = (k + 1) % segs
                mb.face([r0[k], r0[nk], r1[nk], r1[k]])
        # Inner crater rim + bottom
        inner_top = [mb.vert((0.23 * math.cos(2 * math.pi * k / segs), 0.23 * math.sin(2 * math.pi * k / segs), 0.78),
                             (k / segs, 0.35)) for k in range(segs)]
        crater_bot = mb.vert((0.0, 0.0, 0.32), (0.5, 0.05))
        for k in range(segs):
            nk = (k + 1) % segs
            mb.face([rings[-1][k], rings[-1][nk], inner_top[nk], inner_top[k]])
            mb.face([inner_top[k], inner_top[nk], crater_bot])

    mb.finish()
    verts = [v.co.copy() for v in mb.bm.verts]
    uvs = [mb.uv[v] for v in mb.bm.verts]
    v_idx = {v: i for i, v in enumerate(mb.bm.verts)}
    tris = [[v_idx[v] for v in fc.verts] for fc in mb.bm.faces]
    mb.bm.free()
    return verts, uvs, tris


def rotation_from_z_to_normal(n_blender: Vector) -> Matrix:
    """Build 3x3 rotation matrix aligning local +Z to surface normal n_blender."""
    z_axis = n_blender.normalized()
    ref = Vector((1.0, 0.0, 0.0)) if abs(z_axis.x) < 0.85 else Vector((0.0, 1.0, 0.0))
    x_axis = ref.cross(z_axis).normalized()
    y_axis = z_axis.cross(x_axis).normalized()
    return Matrix((
        (x_axis.x, y_axis.x, z_axis.x),
        (x_axis.y, y_axis.y, z_axis.y),
        (x_axis.z, y_axis.z, z_axis.z),
    ))


def generate_dense_coral_carpet(seed: int, rock_tris, terrain_rock_tris, pipe_pts, coll_corals):
    """Sample >= 2,200 coral clusters on real rock & slope triangles, merged into spatial cell OBJs."""
    rng = np.random.default_rng(seed + 777)
    kinds = [
        "staghorn", "table", "brain", "tube", "fan",
        "anemone", "soft_tree", "plate_tier", "cauliflower", "barrel_sponge",
    ]
    # Preferred atlas color tiles per coral type (creams, beiges, pinks, purples, oranges, turquoise)
    kind_palettes = {
        "staghorn": [0, 1, 2, 7, 10],
        "table": [0, 1, 7, 12, 10],
        "brain": [7, 1, 9, 12, 0],
        "tube": [3, 4, 5, 11, 15],
        "fan": [2, 3, 4, 8, 15],
        "anemone": [3, 5, 6, 10, 11],
        "soft_tree": [4, 5, 3, 11, 6],
        "plate_tier": [0, 1, 5, 6, 12],
        "cauliflower": [0, 2, 3, 7, 10],
        "barrel_sponge": [14, 15, 2, 8],
    }

    # Pre-build 30 coral prototypes (and put one showcase row in .blend!)
    protos = {}
    for ki, kind in enumerate(kinds):
        for var in range(3):
            protos[(kind, var)] = build_coral_prototype(kind, var)

    # Save showcase prototypes in .blend collection (off to side at y = +52 so main scene stays clean)
    for ki, kind in enumerate(kinds):
        verts, uvs, tris = protos[(kind, 0)]
        mb = MeshBuilder()
        vs = [mb.vert(v, atlas_uv(kind_palettes[kind][0], uv[0], uv[1])) for v, uv in zip(verts, uvs)]
        for t in tris:
            mb.face([vs[t[0]], vs[t[1]], vs[t[2]]])
        mb.finish()
        mb.to_blender_object(f"proto_coral_{kind}", coll_corals, loc=(ki * 2.5, 52.0, -3.0))
        mb.bm.free()

    # Subsample pipe points for fast clearance check (avoid corals piercing the pipe!)
    pipe_xy = pipe_pts[::2, :2]
    pipe_z = pipe_pts[::2, 2]

    def clear_of_pipe(pos_ned):
        d2 = (pipe_xy[:, 0] - pos_ned[0]) ** 2 + (pipe_xy[:, 1] - pos_ned[1]) ** 2
        idx = int(np.argmin(d2))
        if d2[idx] < 0.85 * 0.85 and abs(pipe_z[idx] - pos_ned[2]) < 1.1:
            return False
        return True

    # Filter candidate triangles:
    # 1) Bommie & arch triangles (super dense coral carpet covering 100% of exposed rock!)
    rock_cands = [t for t in rock_tris if t[1][2] < 0.15 and 2.3 < t[0][2] < 19.5]
    rock_weights = np.array([t[2] * (1.4 if t[1][2] < -0.35 else 0.9) for t in rock_cands], dtype=np.float64)
    rock_weights /= rock_weights.sum()

    # 2) Sloped seabed rock triangles (dense coral cover on reef crest and upper/mid slope!)
    slope_cands = [t for t in terrain_rock_tris if 2.8 < t[0][2] < 17.8]
    slope_weights = np.array([t[2] * (2.6 if t[0][2] < 9.5 else (1.5 if t[0][2] < 14.0 else 0.7)) for t in slope_cands],
                             dtype=np.float64)
    slope_weights /= slope_weights.sum()

    # Place 1,350 clusters directly on the 8 bommies + arch, and 1,150 clusters on the reef slope = 2,500 clusters!
    placements = []  # (pos_ned, normal_ned, kind, var, scale, yaw, color_tile)
    for pool, weights, target_n, is_bommie in [
        (rock_cands, rock_weights, 1350, True),
        (slope_cands, slope_weights, 1150, False),
    ]:
        idxs = rng.choice(len(pool), size=int(target_n * 1.15), replace=True, p=weights)
        added = 0
        for idx in idxs:
            if added >= target_n:
                break
            c_ned, n_ned, _area = pool[int(idx)]
            # Small tangential jitter so multiple corals on a triangle spread organically
            jit = rng.normal(0.0, 0.24 if is_bommie else 0.32, size=3)
            jit = jit - np.dot(jit, n_ned) * n_ned
            pos = c_ned + jit
            if pos[2] < 2.3 or pos[2] > 20.5:
                continue
            if not clear_of_pipe(pos):
                continue

            # Steepness (upward component: -n_ned[2] in [0..1])
            upness = float(max(0.0, min(1.0, -n_ned[2])))
            depth_fac = max(0.50, min(1.15, 1.18 - 0.036 * (pos[2] - 3.5)))
            slope_fac = 0.58 + 0.52 * upness

            # Choose coral type suited to slope orientation (plates/fans on steep walls, tables/staghorn/brain on tops)
            if upness < 0.45:
                kind = str(rng.choice(["plate_tier", "fan", "soft_tree", "cauliflower", "tube", "anemone"]))
            else:
                kind = str(rng.choice(kinds, p=[0.18, 0.14, 0.11, 0.10, 0.08, 0.08, 0.09, 0.08, 0.09, 0.05]))
            var = int(rng.integers(0, 3))
            base_scale = float(rng.uniform(0.62, 1.35))
            if kind == "table":
                base_scale *= 1.15
            elif kind == "barrel_sponge":
                base_scale *= 1.05
            scale = base_scale * depth_fac * slope_fac
            yaw = float(rng.uniform(0.0, 2.0 * math.pi))
            pal = kind_palettes[kind]
            color_tile = int(pal[int(rng.integers(0, len(pal)))])

            # Sink root 0.08*scale into rock along -normal so zero floating corals!
            pos_seated = pos - n_ned * (0.08 * scale)
            placements.append((pos_ned := pos_seated, n_ned, kind, var, scale, yaw, color_tile))
            added += 1

    # Merge corals into spatial cells of 16x16 m -> ~35-42 static entities total!
    cell_size = 16.0
    cells = {}
    for item in placements:
        p = item[0]
        key = (int(math.floor((p[0] - X_MIN) / cell_size)), int(math.floor((p[1] - Y_MIN) / cell_size)))
        cells.setdefault(key, []).append(item)

    coral_items = []
    coral_tris_total = 0
    for (cx_i, cy_i) in sorted(cells.keys()):
        items = cells[(cx_i, cy_i)]
        pts_c = np.array([it[0] for it in items])
        origin_ned = np.mean(pts_c, axis=0)
        # Put tiny collision box buried 1.5 m beneath cell origin (inside rock/seabed)
        mb = MeshBuilder()
        for (pos_ned, n_ned, kind, var, scale, yaw, color_tile) in items:
            p_verts, p_uvs, p_tris = protos[(kind, var)]
            # Local offset in Blender frame: (dx, -dy, -dz)
            rel_b = Vector((pos_ned[0] - origin_ned[0], -(pos_ned[1] - origin_ned[1]), -(pos_ned[2] - origin_ned[2])))
            n_b = Vector((n_ned[0], -n_ned[1], -n_ned[2])).normalized()
            rot_align = rotation_from_z_to_normal(n_b)
            rot_yaw = Matrix.Rotation(yaw, 3, "Z")
            M = rot_align @ rot_yaw
            v_objs = []
            for pv, puv in zip(p_verts, p_uvs):
                co = rel_b + (M @ (pv * scale))
                v_objs.append(mb.vert(co, atlas_uv(color_tile, puv[0], puv[1])))
            for t in p_tris:
                mb.face([v_objs[t[0]], v_objs[t[1]], v_objs[t[2]]])
        mb.finish()
        cname = f"coral_cell_{cx_i}_{cy_i}"
        _, nvis = mb.write_obj(MESH_DIR / f"{cname}.obj")
        coral_tris_total += nvis
        mb.bm.free()

        coral_items.append({
            "name": f"reef2_{cname}",
            "vis": f"reef2/mesh/{cname}.obj",
            "phy": "reef2/mesh/tiny_box_phy.obj",
            "look": "reef2_coral_atlas",
            "xyz": (float(origin_ned[0]), float(origin_ned[1]), float(origin_ned[2])),
            "rpy": (0.0, 0.0, 0.0),
            "vis_tris": nvis,
            "phy_tris": 12,
        })

    return coral_items, len(placements), coral_tris_total


# ---------------------------------------------------------------------------
# 2.3 Bigger, High-Detail Volumetric Fish (650-1400 tris) + Terrain-Avoiding Looping Paths
# ---------------------------------------------------------------------------

def build_volumetric_fish_mesh(length: float, height_r: float, width_r: float, tail_split: bool = False):
    """Build plump 3D fish mesh (650-1300 tris) with volumetric body, dorsal/pectoral/pelvic fins, forked tail, and protruding eyes."""
    mb = MeshBuilder()
    # Body lofting: 18 stations along +X (head at +L/2, tail at -L/2 in Stonefish/Blender +X forward!)
    n_u = 18
    n_v = 16
    x_tail_cut = -0.30 * length  # if tail_split, body ends at peduncle
    rings = []
    for i in range(n_u):
        # u = 0 at snout (+L/2), u = 1 at tail end (-L/2)
        u = i / float(n_u - 1)
        if tail_split and u > 0.80:
            break
        x = (0.5 - u) * length
        # Smooth fusiform profile: rounded nose, plump belly, tapered caudal peduncle
        if u < 0.25:
            t = u / 0.25
            h_prof = math.sin(t * math.pi * 0.5) ** 0.72
            w_prof = math.sin(t * math.pi * 0.5) ** 0.78
        else:
            t = (u - 0.25) / 0.75
            h_prof = max(0.11, math.cos(t * math.pi * 0.46) ** 1.15)
            w_prof = max(0.08, math.cos(t * math.pi * 0.48) ** 1.35)
        ry = 0.5 * width_r * length * w_prof
        rz = 0.5 * height_r * length * h_prof
        ring = []
        for k in range(n_v):
            ang = 2.0 * math.pi * k / n_v
            # k=0 at top (+Z), k=n_v/2 at belly (-Z)
            y = ry * math.sin(ang)
            z = rz * math.cos(ang)
            v_uv = 0.5 + 0.5 * math.cos(ang)
            ring.append(mb.vert((x, y, z), (u * 0.84, v_uv)))
        rings.append(ring)

    for r0, r1 in zip(rings, rings[1:]):
        for k in range(n_v):
            nk = (k + 1) % n_v
            mb.face([r0[k], r1[k], r1[nk], r0[nk]])
    # Snout & tail caps
    snout = mb.vert((0.52 * length, 0.0, 0.0), (0.0, 0.5))
    for k in range(n_v):
        nk = (k + 1) % n_v
        mb.face([snout, rings[0][nk], rings[0][k]])
    end_c = mb.vert((rings[-1][0].co.x - 0.02 * length, 0.0, 0.0), (0.84, 0.5))
    for k in range(n_v):
        nk = (k + 1) % n_v
        mb.face([end_c, rings[-1][k], rings[-1][nk]])

    # Sleek flush 3D eyeballs (both sides, mapped to dark pupil UV region)
    eye_x = 0.33 * length
    eye_y = 0.34 * width_r * length
    eye_z = 0.13 * height_r * length
    eye_r = 0.024 * length
    for sgn in (-1.0, 1.0):
        ret = bmesh.ops.create_icosphere(mb.bm, subdivisions=1, radius=eye_r)
        for v in ret["verts"]:
            lx, lz = v.co.x, v.co.z
            v.co = Vector((lx * 1.0 + eye_x, v.co.y * 0.65 + sgn * eye_y, lz * 1.0 + eye_z))
            mb.uv[v] = (0.12 + 0.008 * (lx / max(1e-4, eye_r)), 0.58 + 0.008 * (lz / max(1e-4, eye_r)))

    # Dorsal fin (volumetric thin wedge along top spine)
    d_xs = [0.22, 0.06, -0.10, -0.22]
    d_hs = [0.04, 0.24, 0.20, 0.06]
    d_base_z = [0.42 * height_r * length * s for s in (0.92, 0.96, 0.82, 0.58)]
    d_thick = 0.012 * length
    for side in (-1.0, 1.0):
        top_v = [mb.vert((d_xs[i] * length, side * d_thick * 0.3, d_base_z[i] + d_hs[i] * length),
                         (0.32 + 0.12 * i, 0.96)) for i in range(4)]
        bot_v = [mb.vert((d_xs[i] * length, side * d_thick, d_base_z[i] - 0.02 * length),
                         (0.32 + 0.12 * i, 0.78)) for i in range(4)]
        for i in range(3):
            if side > 0:
                mb.face([bot_v[i], bot_v[i + 1], top_v[i + 1], top_v[i]])
            else:
                mb.face([bot_v[i + 1], bot_v[i], top_v[i], top_v[i + 1]])

    # Pectoral fins (swept back, volumetric two-sided)
    for sgn in (-1.0, 1.0):
        p_root0 = mb.vert((0.20 * length, sgn * 0.42 * width_r * length, -0.04 * height_r * length), (0.28, 0.35))
        p_root1 = mb.vert((0.06 * length, sgn * 0.44 * width_r * length, -0.12 * height_r * length), (0.38, 0.28))
        p_tip0 = mb.vert((-0.02 * length, sgn * (0.44 * width_r + 0.24) * length, -0.06 * height_r * length), (0.48, 0.25))
        p_tip1 = mb.vert((-0.12 * length, sgn * (0.44 * width_r + 0.20) * length, -0.16 * height_r * length), (0.54, 0.20))
        mb.face([p_root0, p_root1, p_tip1, p_tip0], two_sided=True)

    # Anal / pelvic ventral fin
    v0 = mb.vert((-0.02 * length, 0.0, -0.44 * height_r * length), (0.45, 0.14))
    v1 = mb.vert((-0.24 * length, 0.0, -0.26 * height_r * length), (0.68, 0.18))
    v2 = mb.vert((-0.22 * length, 0.0, -0.44 * height_r * length), (0.64, 0.06))
    mb.face([v0, v1, v2], two_sided=True)

    # Forked caudal tail fin (unless split into animated tail part)
    if not tail_split:
        t0 = mb.vert((-0.30 * length, 0.0, 0.05 * height_r * length), (0.82, 0.62))
        t1 = mb.vert((-0.30 * length, 0.0, -0.05 * height_r * length), (0.82, 0.38))
        t_top = mb.vert((-0.56 * length, 0.0, 0.28 * length), (0.99, 0.92))
        t_mid = mb.vert((-0.44 * length, 0.0, 0.0), (0.92, 0.50))
        t_bot = mb.vert((-0.56 * length, 0.0, -0.26 * length), (0.99, 0.08))
        mb.face([t0, t_mid, t_top], two_sided=True)
        mb.face([t0, t1, t_mid], two_sided=True)
        mb.face([t1, t_bot, t_mid], two_sided=True)

    mb.finish()
    return mb


def build_tail_fin_mesh(length: float, height_r: float, shark_style: bool = False):
    """Separate animated volumetric tail fin pivoted at origin (for tail wagging on big fish)."""
    mb = MeshBuilder()
    top_z = (0.36 if shark_style else 0.28) * length
    bot_z = (-0.22 if shark_style else -0.26) * length
    nx, nz = 5, 7
    grid_l, grid_r = [], []
    for ix in range(nx):
        u = ix / (nx - 1)
        x = -u * 0.28 * length
        z_hi = (0.06 * height_r * length) * (1.0 - u) + top_z * (u ** 0.85)
        z_lo = (-0.06 * height_r * length) * (1.0 - u) + bot_z * (u ** 0.85)
        row_l, row_r = [], []
        for iz in range(nz):
            v = iz / (nz - 1)
            # Fork notch near rear center
            notch = (0.12 * length) * (u ** 1.3) * math.exp(-((v - 0.5) / 0.22) ** 2)
            z = z_lo + (z_hi - z_lo) * v
            thick = 0.018 * length * (1.0 - 0.78 * u) * math.sin(max(0.08, min(0.92, v)) * math.pi)
            row_l.append(mb.vert((x + notch, thick, z), (0.82 + 0.17 * u, 0.1 + 0.8 * v)))
            row_r.append(mb.vert((x + notch, -thick, z), (0.82 + 0.17 * u, 0.1 + 0.8 * v)))
        grid_l.append(row_l)
        grid_r.append(row_r)
    for ix in range(nx - 1):
        for iz in range(nz - 1):
            mb.face([grid_l[ix][iz], grid_l[ix + 1][iz], grid_l[ix + 1][iz + 1], grid_l[ix][iz + 1]])
            mb.face([grid_r[ix][iz], grid_r[ix][iz + 1], grid_r[ix + 1][iz + 1], grid_r[ix + 1][iz]])
    mb.finish()
    return mb


def build_manta_mesh(wingspan: float = 4.5):
    """Build volumetric manta ray mesh (~1050 tris) with swept wings, cephalic fins, and whip tail."""
    mb = MeshBuilder()
    L = wingspan * 0.58
    nx, ny = 16, 22
    top_g, bot_g = [], []
    for ix in range(nx):
        u = ix / (nx - 1)
        x = (0.5 - u) * L
        # Diamond wing span envelope
        span_u = math.sin(min(1.0, u / 0.48) * math.pi * 0.5) if u < 0.48 else max(0.06, ((1.0 - u) / 0.52) ** 0.85)
        half_w = 0.5 * wingspan * span_u
        t_row, b_row = [], []
        for iy in range(ny):
            sv = (iy / (ny - 1)) * 2.0 - 1.0  # -1..1
            y = sv * half_w
            wing_camber = 0.16 * wingspan * 0.12 * math.sin(abs(sv) * math.pi)
            thick = 0.11 * L * (1.0 - abs(sv) ** 1.3) * math.sin(max(0.05, min(0.95, u)) * math.pi)
            t_row.append(mb.vert((x, y, wing_camber + thick), (u * 0.82, 0.5 + 0.45 * (1.0 - abs(sv)))))
            b_row.append(mb.vert((x, y, wing_camber - thick * 0.55), (u * 0.82, 0.15 + 0.25 * abs(sv))))
        top_g.append(t_row)
        bot_g.append(b_row)
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            mb.face([top_g[ix][iy], top_g[ix + 1][iy], top_g[ix + 1][iy + 1], top_g[ix][iy + 1]])
            mb.face([bot_g[ix][iy], bot_g[ix][iy + 1], bot_g[ix + 1][iy + 1], bot_g[ix + 1][iy]])
    # Stitch wing edges
    for ix in range(nx - 1):
        mb.face([top_g[ix][0], bot_g[ix][0], bot_g[ix + 1][0], top_g[ix + 1][0]])
        mb.face([top_g[ix][-1], top_g[ix + 1][-1], bot_g[ix + 1][-1], bot_g[ix][-1]])
    # Cephalic horn fins at front
    for sgn in (-1.0, 1.0):
        mb.tube(
            [Vector((0.46 * L, sgn * 0.12 * wingspan, 0.0)), Vector((0.64 * L, sgn * 0.10 * wingspan, -0.02 * L))],
            [0.055 * L, 0.02 * L], 6, lambda _p, i, j, s: (0.08, 0.5), cap=True
        )
    # Long whip tail
    tail_pts = [Vector((-0.45 * L - 0.18 * L * k, 0.0, -0.02 * k)) for k in range(7)]
    tail_r = [0.035 * L * (1.0 - 0.13 * k) for k in range(7)]
    mb.tube(tail_pts, tail_r, 6, lambda _p, i, j, s: (0.90, 0.5), cap=True)
    mb.finish()
    return mb


def build_turtle_mesh(length: float = 1.3):
    """Build volumetric green sea turtle (~950 tris): domed carapace, head, and 4 flippers."""
    mb = MeshBuilder()
    # Domed shell (carapace + plastron)
    ret = bmesh.ops.create_icosphere(mb.bm, subdivisions=3, radius=1.0)
    for v in ret["verts"]:
        p = v.co
        x = p.x * 0.44 * length
        y = p.y * 0.35 * length
        z = (p.z * 0.18 if p.z >= 0 else p.z * 0.07) * length
        v.co = Vector((x, y, z))
        mb.uv[v] = (0.5 - p.x * 0.35, 0.72 if p.z >= 0 else 0.22)
    # Head + neck
    mb.tube(
        [Vector((0.36 * length, 0.0, 0.0)), Vector((0.54 * length, 0.0, 0.04 * length)), Vector((0.62 * length, 0.0, 0.03 * length))],
        [0.09 * length, 0.085 * length, 0.05 * length], 8, lambda _p, i, j, s: (0.08, 0.55), cap=True
    )
    # Front long flippers + rear shorter flippers
    for sgn in (-1.0, 1.0):
        mb.tube(
            [
                Vector((0.24 * length, sgn * 0.26 * length, -0.02 * length)),
                Vector((0.16 * length, sgn * 0.56 * length, -0.03 * length)),
                Vector((-0.06 * length, sgn * 0.74 * length, -0.01 * length)),
            ],
            [0.08 * length, 0.065 * length, 0.025 * length], 6, lambda _p, i, j, s: (0.45, 0.25), cap=True
        )
        mb.tube(
            [
                Vector((-0.30 * length, sgn * 0.22 * length, -0.03 * length)),
                Vector((-0.52 * length, sgn * 0.32 * length, -0.02 * length)),
            ],
            [0.065 * length, 0.028 * length], 6, lambda _p, i, j, s: (0.75, 0.25), cap=True
        )
    mb.finish()
    return mb


def ceiling_depth_ned(x: float, y: float, rock_obstacles) -> float:
    """Shallowest solid obstacle depth (smallest NED Z) at (x, y), combining terrain + all rocks/arch."""
    z_min = terrain_depth_ned(x, y)
    for ox, oy, rad, top_z in rock_obstacles:
        if math.hypot(x - ox, y - oy) < rad + 1.0:
            z_min = min(z_min, top_z)
    return z_min


def make_closed_fish_keypoints(cx, cy, rx, ry, base_z, amp_z, period, n_pts, phase, cw, rock_obstacles,
                               min_clearance=0.85):
    """Generate closed Catmull-Rom keypoints clearing all terrain + rocks with continuous unwrapped yaw."""
    pts = []
    for k in range(n_pts):
        th = phase + (1.0 if cw else -1.0) * 2.0 * math.pi * k / n_pts
        x = cx + rx * math.cos(th) + 0.14 * rx * math.sin(2.0 * th)
        y = cy + ry * math.sin(th) + 0.12 * ry * math.cos(2.0 * th)
        x = max(X_MIN + 4.0, min(X_MAX - 4.0, x))
        y = max(Y_MIN + 4.0, min(Y_MAX - 4.0, y))
        z_des = base_z + amp_z * math.sin(2.0 * th + phase)
        ceil_z = ceiling_depth_ned(x, y, rock_obstacles)
        z = min(z_des, ceil_z - min_clearance)
        z = max(1.3, z)
        pts.append((x, y, z))

    # Compute continuous unwrapped yaw from forward tangents
    kps = []
    prev_yaw = None
    for k in range(n_pts + 1):
        i = k % n_pts
        p_prev = pts[(i - 1) % n_pts]
        p_next = pts[(i + 1) % n_pts]
        dx = p_next[0] - p_prev[0]
        dy = p_next[1] - p_prev[1]
        dz = p_next[2] - p_prev[2]
        raw_yaw = math.atan2(dy, dx)
        if prev_yaw is None:
            yaw = raw_yaw
        else:
            d = raw_yaw - prev_yaw
            while d > math.pi:
                d -= 2.0 * math.pi
            while d < -math.pi:
                d += 2.0 * math.pi
            yaw = prev_yaw + d
        prev_yaw = yaw
        pitch = max(-0.22, min(0.22, -math.atan2(dz, max(0.2, math.hypot(dx, dy)))))
        t_val = period * k / float(n_pts)
        kps.append((t_val, pts[i][0], pts[i][1], pts[i][2], 0.0, pitch, yaw))
    return kps


def generate_fish_fleet(seed: int, rock_obstacles, robot_start, coll_fish):
    """Build 12 small reef species + 6 big animal species (all 650-1400 tris) and terrain-safe looping paths."""
    rng = np.random.default_rng(seed + 303)
    small_species = [
        ("anthias_orange", 0.62, 0.36, 0.24, "reef2_fish_anthias_orange"),
        ("clown",          0.58, 0.42, 0.26, "reef2_fish_clown"),
        ("blue_tang",      0.72, 0.48, 0.22, "reef2_fish_blue_tang"),
        ("yellow_tang",    0.68, 0.54, 0.20, "reef2_fish_yellow_tang"),
        ("butterfly",      0.66, 0.56, 0.20, "reef2_fish_butterfly"),
        ("emperor",        0.88, 0.50, 0.24, "reef2_fish_emperor"),
        ("gramma",         0.56, 0.36, 0.22, "reef2_fish_gramma"),
        ("parrot",         0.94, 0.38, 0.26, "reef2_fish_parrot"),
        ("moorish",        0.74, 0.60, 0.20, "reef2_fish_moorish"),
        ("mandarin",       0.55, 0.40, 0.26, "reef2_fish_mandarin"),
        ("chromis_cyan",   0.60, 0.38, 0.22, "reef2_fish_chromis_cyan"),
        ("damselfish_gold",0.58, 0.44, 0.22, "reef2_fish_damselfish_gold"),
    ]
    big_species = [
        ("napoleon",  2.0, 0.44, 0.28, "reef2_fish_napoleon",  True),
        ("grouper",   1.8, 0.44, 0.32, "reef2_fish_grouper",   False),
        ("shark",     3.0, 0.26, 0.22, "reef2_fish_shark",     True),
        ("manta",     4.5, 0.0,  0.0,  "reef2_fish_manta",     False),
        ("turtle",    1.3, 0.0,  0.0,  "reef2_fish_turtle",    False),
        ("barracuda", 1.5, 0.20, 0.16, "reef2_fish_barracuda", False),
    ]

    fish_mesh_tris = {}
    x_slot = 0.0
    for sp, L, hr, wr, _look in small_species:
        mb = build_volumetric_fish_mesh(L, hr, wr, tail_split=False)
        _, nt = mb.write_obj(MESH_DIR / f"fish_{sp}.obj")
        fish_mesh_tris[sp] = nt
        mb.to_blender_object(f"proto_fish_{sp}", coll_fish, loc=(x_slot, 58.0, -3.0))
        mb.bm.free()
        x_slot += 1.8

    for sp, L, hr, wr, _look, split_tail in big_species:
        if sp == "manta":
            mb = build_manta_mesh(L)
        elif sp == "turtle":
            mb = build_turtle_mesh(L)
        else:
            mb = build_volumetric_fish_mesh(L, hr, wr, tail_split=split_tail)
        _, nt = mb.write_obj(MESH_DIR / f"fish_{sp}.obj")
        fish_mesh_tris[sp] = nt
        mb.to_blender_object(f"proto_fish_{sp}", coll_fish, loc=(x_slot, 63.0, -3.0))
        mb.bm.free()
        if split_tail:
            mbt = build_tail_fin_mesh(L, hr, shark_style=(sp == "shark"))
            _, ntt = mbt.write_obj(MESH_DIR / f"fish_{sp}_tail.obj")
            fish_mesh_tris[sp + "_tail"] = ntt
            mbt.bm.free()
        x_slot += 4.5

    rx0, ry0, rz0, ryaw0 = robot_start
    # Point 4.5 m directly ahead of robot's start camera!
    cam_ahead_x = rx0 + 4.5 * math.cos(ryaw0)
    cam_ahead_y = ry0 + 4.5 * math.sin(ryaw0)

    animated_entries = []
    fid = 0
    small_count = 0
    anthias_count = 0
    big_count = 0

    def add_fish(sp, look, kps, tail_offset_x=0.0):
        nonlocal fid
        name = f"Reef2Fish_{sp}_{fid:03d}"
        fid += 1
        animated_entries.append((name, f"reef2/mesh/fish_{sp}.obj", look, kps))
        if tail_offset_x != 0.0:
            # Optional wagging tail entity synchronized with parent trajectory (+-14 deg yaw oscillation)
            t_kps = []
            for idx, (tm, x, y, z, r, p, yw) in enumerate(kps):
                # Position tail pivot behind fish body center along heading
                tx = x + tail_offset_x * math.cos(yw)
                ty = y + tail_offset_x * math.sin(yw)
                wag = 0.24 * math.sin(2.0 * math.pi * idx / 2.0) if idx < len(kps) - 1 else 0.0
                t_kps.append((tm, tx, ty, z, r, p, yw + wag))
            animated_entries.append((f"{name}_tail", f"reef2/mesh/fish_{sp}_tail.obj", look, t_kps))

    # 1) Hero Anthias orange school (52 fish total):
    #    - 18 fish swimming directly across the robot's camera within the first 20 s!
    #    - 34 fish swarming right above the shallow coral crest & bommie_0/bommie_1 (z = 2.0..4.5 m)!
    for k in range(18):
        ox = float(rng.uniform(-2.0, 2.0))
        oy = float(rng.uniform(-2.2, 2.2))
        oz = float(rng.uniform(-0.8, 0.7))
        # Elliptical loop passing straight through cam_ahead at t ~ 4..16 s
        phase = -0.35 + (k % 6) * 0.14
        kps = make_closed_fish_keypoints(
            cam_ahead_x + 2.5 + ox, cam_ahead_y + oy,
            rx=4.8, ry=3.8, base_z=max(2.0, rz0 + oz), amp_z=0.45,
            period=22.0 + (k % 5) * 1.2, n_pts=12, phase=phase, cw=(k % 2 == 0),
            rock_obstacles=rock_obstacles, min_clearance=0.80,
        )
        add_fish("anthias_orange", "reef2_fish_anthias_orange", kps)
        anthias_count += 1
        small_count += 1

    for k in range(34):
        cluster_c = [(13.5, -19.5, 2.4), (19.5, -8.5, 3.2), (32.5, -20.5, 3.4)][k % 3]
        kps = make_closed_fish_keypoints(
            cluster_c[0] + float(rng.uniform(-3.0, 3.0)),
            cluster_c[1] + float(rng.uniform(-3.0, 3.0)),
            rx=float(rng.uniform(3.2, 6.2)), ry=float(rng.uniform(2.8, 5.2)),
            base_z=cluster_c[2] + float(rng.uniform(-0.5, 1.0)), amp_z=0.55,
            period=float(rng.uniform(18.0, 28.0)), n_pts=12,
            phase=float(rng.uniform(0, 2 * math.pi)), cw=(k % 2 == 0),
            rock_obstacles=rock_obstacles, min_clearance=0.80,
        )
        add_fish("anthias_orange", "reef2_fish_anthias_orange", kps)
        anthias_count += 1
        small_count += 1

    # 2) Other 11 small reef species (5 fish each = 55 fish, spread along crest, slope, arch & pipe)
    for sp, _L, _hr, _wr, look in small_species[1:]:
        for k in range(5):
            if k == 0:
                # Guarantee mixed colorful species also pass near camera start!
                cx = cam_ahead_x + float(rng.uniform(-1.5, 4.5))
                cy = cam_ahead_y + float(rng.uniform(-3.5, 3.5))
                bz = rz0 + float(rng.uniform(-0.6, 0.8))
            else:
                cx = float(rng.uniform(8.0, 88.0))
                cy = float(rng.uniform(-24.0, 24.0))
                bz = ceiling_depth_ned(cx, cy, rock_obstacles) - float(rng.uniform(1.4, 3.6))
            kps = make_closed_fish_keypoints(
                cx, cy, rx=float(rng.uniform(4.0, 9.0)), ry=float(rng.uniform(3.5, 7.5)),
                base_z=max(1.8, bz), amp_z=0.75,
                period=float(rng.uniform(22.0, 38.0)), n_pts=12,
                phase=float(rng.uniform(0, 2 * math.pi)), cw=(k % 2 == 0),
                rock_obstacles=rock_obstacles, min_clearance=0.85,
            )
            add_fish(sp, look, kps)
            small_count += 1

    # 3) 20 Big Animals: 3 Napoleon (2 m), 3 Grouper (1.8 m), 3 Reef Shark (3 m),
    #    2 Manta (4.5 m), 3 Sea Turtle (1.3 m), 6 Barracuda (school, 1.5 m)
    big_plans = [
        ("napoleon", "reef2_fish_napoleon", 3, -0.60, [
            (cam_ahead_x + 4.0, cam_ahead_y - 2.0, 7.5, 5.5, 4.0, 32.0),
            (34.0, -10.0, 9.0, 7.0, 5.5, 38.0),
            (60.0, 2.0, 11.0, 8.0, 8.5, 42.0),
        ]),
        ("grouper", "reef2_fish_grouper", 3, 0.0, [
            (22.0, -6.0, 6.0, 5.0, 5.5, 34.0),
            (46.0, -10.0, 7.5, 6.0, 7.0, 40.0),
            (72.0, 12.0, 8.5, 7.0, 11.5, 44.0),
        ]),
        ("shark", "reef2_fish_shark", 3, -0.90, [
            (26.0, -8.0, 14.0, 10.0, 4.2, 40.0),
            (54.0, 0.0, 16.0, 12.0, 6.2, 46.0),
            (78.0, 10.0, 15.0, 11.0, 9.0, 48.0),
        ]),
        ("manta", "reef2_fish_manta", 2, 0.0, [
            (32.0, -4.0, 18.0, 13.0, 3.4, 48.0),
            (66.0, 6.0, 20.0, 14.0, 5.2, 54.0),
        ]),
        ("turtle", "reef2_fish_turtle", 3, 0.0, [
            (cam_ahead_x + 3.0, cam_ahead_y + 1.5, 6.5, 5.0, 3.6, 34.0),
            (40.0, -14.0, 8.0, 6.5, 4.2, 40.0),
            (58.0, 8.0, 9.0, 7.0, 6.5, 44.0),
        ]),
    ]
    for sp, look, _cnt, tail_off, specs in big_plans:
        for idx, (cx, cy, rx, ry, bz, per) in enumerate(specs):
            kps = make_closed_fish_keypoints(
                cx, cy, rx=rx, ry=ry, base_z=bz, amp_z=0.7,
                period=per, n_pts=16, phase=idx * 1.4, cw=(idx % 2 == 0),
                rock_obstacles=rock_obstacles, min_clearance=1.20,
            )
            add_fish(sp, look, kps, tail_offset_x=tail_off)
            big_count += 1

    # Tight formation school of 6 Barracudas patrolling mid-slope
    for k in range(6):
        ox = (k % 3) * 1.6 - 1.6
        oy = (k // 3) * 1.4 - 0.7
        oz = (k % 2) * 0.55 - 0.25
        kps = make_closed_fish_keypoints(
            42.0 + ox, 2.0 + oy, rx=13.0, ry=9.0, base_z=5.6 + oz, amp_z=0.5,
            period=34.0, n_pts=14, phase=0.2 + k * 0.05, cw=True,
            rock_obstacles=rock_obstacles, min_clearance=1.10,
        )
        add_fish("barracuda", "reef2_fish_barracuda", kps)
        big_count += 1

    fish_total_tris = sum(fish_mesh_tris.get(e[0].split("_")[1] if len(e[0].split("_")) > 1 else "", 800) for e in animated_entries)
    # Exact triangle count per animated entity
    fish_total_tris = 0
    for name, mesh_rel, _, _ in animated_entries:
        stem = pathlib.Path(mesh_rel).stem.replace("fish_", "")
        fish_total_tris += fish_mesh_tris.get(stem, 0)

    return animated_entries, {
        "small_count": small_count,
        "anthias_count": anthias_count,
        "big_count": big_count,
        "animated_entities": len(animated_entries),
        "tris": fish_total_tris,
        "mesh_tris_range": (min(fish_mesh_tris.values()), max(fish_mesh_tris.values())),
    }


# ---------------------------------------------------------------------------
# Write Stonefish XML Scenario Files (reef2_looks, reef2_static, reef2_pipe, reef2_fish, coral_reef2[_rov])
# ---------------------------------------------------------------------------

def write_tiny_box_phy():
    mb = MeshBuilder()
    s = 0.08
    # Buried 0.8 m below origin (positive NED Z = -Z in Blender) so it sits harmlessly inside rock
    vs = [mb.vert((x, y, z - 0.8), (0.0, 0.0)) for x in (-s, s) for y in (-s, s) for z in (-s, s)]
    for q in [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]:
        mb.face([vs[k] for k in q])
    mb.finish()
    mb.write_obj(MESH_DIR / "tiny_box_phy.obj")
    mb.bm.free()


def write_scenario_files(terrain_items, rock_items, coral_items, pipe_items, animated_entries, robot_start):
    # 1) reef2_looks.scn
    looks = [
        '<?xml version="1.0"?>',
        "<scenario>",
        "    <looks>",
        '        <look name="reef2_rock" gray="1.0" roughness="0.90" metalness="0.0" texture="reef2/texture/terrain_rock.png" normal_map="reef2/texture/terrain_rock_n.png"/>',
        '        <look name="reef2_sand" gray="1.0" roughness="0.95" metalness="0.0" texture="reef2/texture/terrain_sand.png" normal_map="reef2/texture/terrain_sand_n.png"/>',
        '        <look name="reef2_coral_atlas" gray="1.0" roughness="0.82" metalness="0.0" texture="reef2/texture/coral_atlas.png" normal_map="reef2/texture/coral_atlas_n.png"/>',
        '        <look name="reef2_pipe" gray="1.0" roughness="0.58" metalness="0.22" texture="network/texture/pipe_main_albedo.png" normal_map="network/texture/pipe_main_normal.png"/>',
        '        <look name="reef2_pipe_support" gray="1.0" roughness="0.88" metalness="0.05" texture="reef2/texture/pipe_support.png" normal_map="reef2/texture/pipe_support_n.png"/>',
        '        <look name="reef2_anode" rgb="0.72 0.76 0.80" roughness="0.38" metalness="0.65"/>',
        # New reef2 fish looks
        '        <look name="reef2_fish_anthias_orange" gray="1.0" roughness="0.38" metalness="0.06" texture="reef2/texture/fish_anthias_orange.png"/>',
        '        <look name="reef2_fish_chromis_cyan" gray="1.0" roughness="0.35" metalness="0.10" texture="reef2/texture/fish_chromis_cyan.png"/>',
        '        <look name="reef2_fish_damselfish_gold" gray="1.0" roughness="0.38" metalness="0.06" texture="reef2/texture/fish_damselfish_gold.png"/>',
        '        <look name="reef2_fish_turtle" gray="1.0" roughness="0.62" metalness="0.02" texture="reef2/texture/fish_turtle.png"/>',
        '        <look name="reef2_fish_barracuda" gray="1.0" roughness="0.28" metalness="0.28" texture="reef2/texture/fish_barracuda.png"/>',
    ]
    # Reuse 13 crisp fish textures already present in data/reef/texture/
    for sp in ("clown", "blue_tang", "yellow_tang", "butterfly", "emperor", "gramma",
               "parrot", "moorish", "mandarin", "napoleon", "grouper", "shark", "manta"):
        looks.append(f'        <look name="reef2_fish_{sp}" gray="1.0" roughness="0.40" metalness="0.05" texture="reef/texture/fish_{sp}.png"/>')
    looks += ["    </looks>", "</scenario>", ""]
    (SCN_DIR / "reef2_looks.scn").write_text("\n".join(looks), encoding="utf-8")

    def fmt_static(it):
        x, y, z = it["xyz"]
        r, p, yw = it["rpy"]
        return (
            f'    <static name="{it["name"]}" type="model">\n'
            f'        <physical><mesh filename="{it["phy"]}" scale="1.0" convex="false"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>\n'
            f'        <visual><mesh filename="{it["vis"]}" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>\n'
            f'        <material name="Neutral"/><look name="{it["look"]}"/>\n'
            f'        <world_transform xyz="{x:.4f} {y:.4f} {z:.4f}" rpy="{r:.4f} {p:.4f} {yw:.4f}"/>\n'
            f'    </static>'
        )

    # 2) reef2_static.scn (terrain + bommies + arch + merged coral cells)
    st_lines = ['<?xml version="1.0"?>', "<scenario>"]
    for it in terrain_items + rock_items + coral_items:
        st_lines.append(fmt_static(it))
    st_lines += ["</scenario>", ""]
    (SCN_DIR / "reef2_static.scn").write_text("\n".join(st_lines), encoding="utf-8")

    # 3) reef2_pipe.scn (curved 3D pipeline segments + flanges + anodes + free-span supports)
    pp_lines = ['<?xml version="1.0"?>', "<scenario>"]
    for it in pipe_items:
        pp_lines.append(fmt_static(it))
    pp_lines += ["</scenario>", ""]
    (SCN_DIR / "reef2_pipe.scn").write_text("\n".join(pp_lines), encoding="utf-8")

    # 4) reef2_fish.scn
    fl_lines = ['<?xml version="1.0"?>', "<scenario>"]
    for name, mesh_rel, look, kps in animated_entries:
        fl_lines.append(f'    <animated name="{name}" type="model" collisions="false">')
        fl_lines.append(f'        <physical><mesh filename="{mesh_rel}" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>')
        fl_lines.append(f'        <visual><mesh filename="{mesh_rel}" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>')
        fl_lines.append(f'        <material name="Neutral"/><look name="{look}"/>')
        fl_lines.append('        <trajectory type="catmull-rom" playback="repeat">')
        for (tm, x, y, z, r, p, yw) in kps:
            fl_lines.append(f'            <keypoint time="{tm:.2f}" xyz="{x:.3f} {y:.3f} {z:.3f}" rpy="{r:.3f} {p:.3f} {yw:.4f}"/>')
        fl_lines.append("        </trajectory>")
        fl_lines.append("    </animated>")
    fl_lines += ["</scenario>", ""]
    (SCN_DIR / "reef2_fish.scn").write_text("\n".join(fl_lines), encoding="utf-8")

    # 5) Robot spawn files (copied from mola_auv_inspection[_rov].scn with updated <world_transform>)
    rx, ry, rz, ryaw = robot_start
    for src_name, dst_name in [
        ("mola_auv_inspection.scn", "mola_auv_reef2.scn"),
        ("mola_auv_inspection_rov.scn", "mola_auv_reef2_rov.scn"),
    ]:
        src_p = SCN_DIR / src_name
        if not src_p.exists():
            continue
        txt = src_p.read_text(encoding="utf-8")
        new_wt = f'<world_transform rpy="0.0 0.0 {ryaw:.5f}" xyz="{rx:.4f} {ry:.4f} {rz:.4f}"/>'
        txt = re.sub(r'<world_transform\s+[^>]+/>', new_wt, txt)
        (SCN_DIR / dst_name).write_text(txt, encoding="utf-8")

    # 6) Top-level coral_reef2.scn & coral_reef2_rov.scn
    # Note: waves height="0.35" gives rippled water surface from below + real Stonefish caustics on the reef!
    for sc_name, rob_scn in [("coral_reef2.scn", "mola_auv_reef2.scn"), ("coral_reef2_rov.scn", "mola_auv_reef2_rov.scn")]:
        xml = f"""<?xml version="1.0"?>
<scenario>
    <!-- Upgraded sloped coral reef scene reef2 (tools/gen_reef2_blender.py):
         120x80 m sloped reef (3-22 m), 8 volumetric bommies, 1 swim-through arch, 2500 coral clusters,
         12 small species + 20 big animals, and a continuously curved ~195 m seabed pipeline (clean, no defects). -->
    <environment>
        <ned latitude="41.7777" longitude="3.0333"/>
        <ocean>
            <water density="1031.0" jerlov="0.0"/>
            <waves height="0.35"/>
            <particles enabled="true"/>
            <current type="uniform">
                <velocity xyz="0.02 0.03 0.0"/>
            </current>
        </ocean>
        <atmosphere>
            <sun azimuth="35.0" elevation="68.0"/>
        </atmosphere>
    </environment>
    <include file="$(find mola_auv_sim)/scenarios/materials_looks.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/reef2_looks.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/reef2_static.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/reef2_pipe.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/reef2_fish.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/{rob_scn}"/>
</scenario>
"""
        (SCN_DIR / sc_name).write_text(xml, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)

    MESH_DIR.mkdir(parents=True, exist_ok=True)
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    CFG_DIR.mkdir(parents=True, exist_ok=True)

    # Clear default Blender scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    coll_terrain = bpy.data.collections.new("Terrain")
    coll_rocks = bpy.data.collections.new("Bommies_And_Arch")
    coll_corals = bpy.data.collections.new("Coral_Prototypes")
    coll_pipe = bpy.data.collections.new("Curved_Pipeline")
    coll_fish = bpy.data.collections.new("Fish_Prototypes")
    for c in (coll_terrain, coll_rocks, coll_corals, coll_pipe, coll_fish):
        scene.collection.children.link(c)

    print(f"[REEF2] Generating textures (seed={seed})...")
    generate_terrain_and_atlas_textures(seed)
    write_tiny_box_phy()

    print("[REEF2] Generating 120x80 m sloped seabed & canyons...")
    terrain_items, terrain_rock_tris, terrain_vis_tris, sand_pct, p90_slope, max_slope = generate_terrain_tiles(coll_terrain)

    print("[REEF2] Generating 8 volumetric bommies + 1 swim-through arch (Voxel Remesh + Decimate)...")
    rock_items, rock_tris, rock_obstacles, rock_vis_tris = generate_bommies_and_arch(seed, coll_rocks)

    print("[REEF2] Generating continuously curved 3D pipeline (no straight > 6 m)...")
    pipe_items, pipe_pts, robot_start, pipe_stats = build_curved_pipeline(seed, rock_obstacles, coll_pipe)

    print("[REEF2] Generating dense coral carpet (>= 2000 clusters) & merging into spatial cells...")
    coral_items, coral_clusters, coral_vis_tris = generate_dense_coral_carpet(
        seed, rock_tris, terrain_rock_tris, pipe_pts, coll_corals
    )

    print("[REEF2] Generating volumetric 3D fish (12 small + 6 big species) & terrain-safe trajectories...")
    animated_entries, fish_stats = generate_fish_fleet(seed, rock_obstacles, robot_start, coll_fish)

    print("[REEF2] Writing Stonefish .scn scenarios & reef2_waypoints.csv...")
    write_scenario_files(terrain_items, rock_items, coral_items, pipe_items, animated_entries, robot_start)

    blend_path = OUT / "reef2_assets.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    # Disk size & verification summary
    all_files = [p for p in OUT.rglob("*") if p.is_file()]
    tot_mb = sum(p.stat().st_size for p in all_files) / 1048576.0
    n_objs = len(list(MESH_DIR.glob("*.obj")))
    n_pngs = len(list(TEX_DIR.glob("*.png")))
    n_static = len(terrain_items) + len(rock_items) + len(coral_items) + len(pipe_items)
    n_anim = len(animated_entries)

    print("\n================ REEF2 GENERATION SUMMARY ================")
    print(f"Seed                     : {seed}")
    print(f"Terrain + Rocks vis tris : {terrain_vis_tris + rock_vis_tris:,} (terrain={terrain_vis_tris:,}, rocks+arch={rock_vis_tris:,}; limit <= 400,000)")
    print(f"Slope                    : p90={p90_slope:.1f} deg, max={max_slope:.1f} deg | sand area={sand_pct:.1f}% (limit <= 30%)")
    print(f"Bommies & Arch           : {len(BOMMIE_SPECS)} bommies (heights {[round(r['height_m'],1) for r in rock_items[:-1]]}) + 1 arch (span={ARCH_SPEC[3]}m, h={ARCH_SPEC[4]}m)")
    print(f"Coral carpet             : {coral_clusters:,} clusters -> {len(coral_items)} merged cell OBJs ({coral_vis_tris:,} vis tris)")
    print(f"Fish fleet               : {fish_stats['small_count']} small (anthias={fish_stats['anthias_count']}), {fish_stats['big_count']} big -> {n_anim} animated ({fish_stats['tris']:,} tris; mesh range {fish_stats['mesh_tris_range']})")
    print(f"Pipeline                 : length={pipe_stats['length_m']:.2f} m | max_straight={pipe_stats['max_straight_m']:.2f} m | min_radius={pipe_stats['min_radius_m']:.2f} m")
    print(f"  depth start->end       : {pipe_stats['depth_start_m']:.2f} m -> {pipe_stats['depth_end_m']:.2f} m (delta={pipe_stats['depth_delta_m']:.2f} m)")
    print(f"  free-spans             : {pipe_stats['freespan_count']} spans, lengths={pipe_stats['freespan_lengths_m']} m, max_gaps={pipe_stats['freespan_gaps_m']} m")
    print(f"  freespan midpoints     : {[(round(p[0],1), round(p[1],1), round(p[2],1)) for p in pipe_stats['freespan_midpoints']]}")
    print(f"  buried sections        : {pipe_stats['buried_count']} spans, lengths={pipe_stats['buried_lengths_m']} m | pipe tris={pipe_stats['tris']:,}")
    print(f"Total static / animated  : {n_static} static (limit <= 150) / {n_anim} animated")
    print(f"Robot start (NED)        : xyz=({robot_start[0]:.2f}, {robot_start[1]:.2f}, {robot_start[2]:.2f}), yaw={math.degrees(robot_start[3]):.1f} deg")
    print(f"Files & disk size        : {n_objs} OBJs, {n_pngs} PNGs, 1 .blend | data/reef2 = {tot_mb:.2f} MB")
    for sample_obj in ("bommie_0.obj", "pipe_seg_00.obj", "fish_anthias_orange.obj"):
        sp = MESH_DIR / sample_obj
        if sp.exists():
            h = hashlib.sha256(sp.read_bytes()).hexdigest()[:16]
            print(f"SHA256[{sample_obj:24s}] = {h}")
    print("==========================================================")


if __name__ == "__main__":
    main()
