"""
Coral reef scene for the MOLA simulator, built with Blender (headless):
  * 7 coral / sponge / rock meshes x 10 colour gradients, ~260 placed instances on a sculpted sandy seabed
  * 9 colourful reef-fish species (with eyes and patterns) in schools, plus big animals:
    Napoleon wrasse, grouper, reef shark, manta ray
  * Stonefish scenario files: coral_reef.scn (MOLA) and coral_reef_rov.scn (ROV shell with arms)

Run:   blender -b --python tools/gen_coral_reef_blender.py
Edit:  open data/reef/reef_assets.blend (every asset laid out in a row, Blender frame X fwd / Z up)

Everything is procedural and seeded, so the scene is reproducible. Fish follow closed looping paths
(Stonefish <animated> trajectories): they do not react to the robot and have no collisions.
"""
import math
import pathlib
import random

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector, noise

ROOT = pathlib.Path(__file__).resolve().parents[1]
PKG = ROOT / "simulation/mbari_vehicles_sim/stonefish_ws/src/MOLA_AUV/mola_auv_sim"
OUT = PKG / "data" / "reef"
SCN = PKG / "scenarios"
SEED = 7
ROBOT_XY = (2.85, 0.0)          # start pose of mola_auv_inspection.scn
SEABED_Z = 6.0                  # depth of flat sand (NED, +down): shallow, so colours survive absorption
ROBOT_Z = 4.5                   # robot start depth in the reef scene
REEF_C = (16.0, 0.0)            # reef centre in world x, y

# ----------------------------------------------------------------------------- textures


def save_png(name, arr):
    """arr: H x W x 3 float 0..1, row 0 = top of image."""
    arr = np.clip(arr, 0, 1)
    h, w = arr.shape[:2]
    img = bpy.data.images.new(name, width=w, height=h, alpha=False)
    rgba = np.concatenate([arr[::-1], np.ones((h, w, 1))], axis=2).astype(np.float32)
    img.pixels = rgba.ravel()
    img.filepath_raw = str(OUT / "texture" / f"{name}.png")
    img.file_format = "PNG"
    img.save()
    return img


CORAL_COLORS = {
    "pink": ((0.45, 0.10, 0.25), (1.00, 0.55, 0.75)),
    "magenta": ((0.35, 0.02, 0.30), (0.95, 0.20, 0.80)),
    "orange": ((0.50, 0.15, 0.02), (1.00, 0.60, 0.15)),
    "yellow": ((0.50, 0.38, 0.02), (1.00, 0.92, 0.30)),
    "purple": ((0.18, 0.06, 0.40), (0.65, 0.45, 1.00)),
    "turquoise": ((0.02, 0.28, 0.32), (0.30, 0.95, 0.90)),
    "red": ((0.40, 0.03, 0.03), (1.00, 0.25, 0.18)),
    "lime": ((0.15, 0.32, 0.03), (0.70, 1.00, 0.30)),
    "ice": ((0.30, 0.40, 0.55), (0.90, 0.97, 1.00)),
    "rock": ((0.16, 0.15, 0.14), (0.48, 0.45, 0.40)),
}


def coral_texture(name, lo, hi, rng):
    h = w = 64
    t = np.linspace(1, 0, h)[:, None, None] ** 0.8          # row 0 = top = tip colour
    base = np.array(lo)[None, None] * (1 - t) + np.array(hi)[None, None] * t
    speck = rng.random((h, w, 1)) * 0.16 - 0.08
    return save_png(f"coral_{name}", base + speck)


def sand_texture(rng):
    n = 512
    yy, xx = np.mgrid[0:n, 0:n] / n * 2 * np.pi              # tileable: integer frequencies only
    a = np.zeros((n, n))
    for _ in range(60):
        fx, fy = rng.integers(1, 14, 2)
        a += np.sin(fx * xx + fy * yy * rng.choice((-1, 1)) + rng.uniform(0, 6.28)) / (fx + fy)
    a += 0.9 * np.sin(3 * xx + 1.5 * np.sin(2 * yy)) / 6      # soft sand ripples
    a = (a - a.min()) / (a.max() - a.min())
    a = 0.8 * a + 0.2 * rng.random((n, n))                    # fine grain
    col = np.array([0.80, 0.72, 0.55])[None, None] * (0.72 + 0.36 * a[..., None])
    return save_png("reef_sand", col)


def fish_canvas(w=256, h=128):
    u = np.linspace(0, 1, w)[None, :].repeat(h, 0)
    v = np.linspace(1, 0, h)[:, None].repeat(w, 1)            # v = 1 at back (top row), 0 at belly
    return u, v


def rgb(c, like):
    return np.ones(like.shape + (3,)) * np.array(c)[None, None]


def mix(a, b, m):
    return a * (1 - m[..., None]) + b * m[..., None]


def band(u, c, w, soft=0.01):
    return np.clip((w / 2 - np.abs(u - c)) / soft, 0, 1)


def add_eye(img, u, v, cu=0.11, cv=0.60, r=0.045):
    d = np.hypot((u - cu) * 2.0, (v - cv))                    # canvas is 2:1
    img = mix(img, rgb((1.0, 0.95, 0.75), u), np.clip((r - d) / 0.006, 0, 1))
    img = mix(img, rgb((0.02, 0.02, 0.02), u), np.clip((r * 0.58 - d) / 0.006, 0, 1))
    hl = np.hypot((u - cu + 0.008) * 2.0, (v - cv - 0.02))
    return mix(img, rgb((1, 1, 1), u), np.clip((r * 0.2 - hl) / 0.004, 0, 1))


def fish_texture(kind):
    u, v = fish_canvas()
    one = np.ones_like(u)
    if kind == "clown":
        img = rgb((1.0, 0.42, 0.04), u)
        for c in (0.24, 0.50, 0.76):
            img = mix(img, rgb((0.03, 0.03, 0.03), u), band(u, c + 0.02 * np.sin(v * 9), 0.115))
            img = mix(img, rgb((1, 1, 1), u), band(u, c + 0.02 * np.sin(v * 9), 0.08))
        img = mix(img, rgb((0.03, 0.03, 0.03), u), np.clip((u - 0.95) / 0.02, 0, 1))
    elif kind == "blue_tang":
        img = rgb((0.05, 0.25, 0.95), u)
        hook = np.clip((0.07 - np.abs(v - 0.62 - 0.16 * np.sin((u - 0.2) * 5.5))) / 0.02, 0, 1) * (u > 0.2) * (u < 0.8)
        img = mix(img, rgb((0.02, 0.02, 0.08), u), hook)
        img = mix(img, rgb((1.0, 0.85, 0.05), u), np.clip((u - 0.80) / 0.03, 0, 1))
    elif kind == "yellow_tang":
        img = rgb((1.0, 0.88, 0.05), u) * (0.82 + 0.18 * v[..., None])
        img = mix(img, rgb((1, 1, 1), u), band(u, 0.80, 0.02) * band(v, 0.5, 0.2))
    elif kind == "butterfly":
        img = mix(rgb((1, 1, 1), u), rgb((1.0, 0.85, 0.05), u), np.clip((u - 0.45) / 0.3, 0, 1))
        for k in range(7):
            img = mix(img, rgb((0.15, 0.15, 0.2), u), band(u - 0.5 * (v - 0.5), 0.25 + 0.07 * k, 0.012) * 0.6)
        img = mix(img, rgb((0.02, 0.02, 0.02), u), band(u, 0.11, 0.055))
        spot = np.hypot((u - 0.78) * 2, v - 0.78)
        img = mix(img, rgb((0.02, 0.02, 0.02), u), np.clip((0.07 - spot) / 0.01, 0, 1))
    elif kind == "emperor":
        img = rgb((0.05, 0.12, 0.55), u)
        img = mix(img, rgb((1.0, 0.85, 0.05), u), (np.sin((v + 0.25 * u) * 60) > 0.1) * (u > 0.22) * one)
        img = mix(img, rgb((0.02, 0.05, 0.25), u), band(u, 0.11, 0.07))
        img = mix(img, rgb((1.0, 0.55, 0.05), u), np.clip((u - 0.84) / 0.03, 0, 1))
    elif kind == "gramma":
        img = mix(rgb((0.55, 0.05, 0.85), u), rgb((1.0, 0.85, 0.05), u), np.clip((u - 0.42) / 0.16, 0, 1))
    elif kind == "parrot":
        img = mix(rgb((0.05, 0.70, 0.75), u), rgb((0.20, 0.85, 0.45), u), v)
        scales = (np.sin(u * 70) * np.sin(v * 38 + u * 35) > 0.55) * (u > 0.2) * one
        img = mix(img, rgb((1.0, 0.45, 0.65), u), scales * 0.8)
        img = mix(img, rgb((1.0, 0.75, 0.10), u), band(v, 0.12, 0.14) * (u < 0.7))
        img = mix(img, rgb((0.95, 0.35, 0.60), u), np.clip((u - 0.86) / 0.03, 0, 1))
    elif kind == "moorish":
        img = rgb((1, 1, 1), u)
        img = mix(img, rgb((1.0, 0.85, 0.05), u), band(u, 0.60, 0.20) * 0.9)
        for c, w in ((0.20, 0.17), (0.50, 0.12), (0.88, 0.14)):
            img = mix(img, rgb((0.02, 0.02, 0.02), u), band(u, c, w))
        img = mix(img, rgb((1.0, 0.5, 0.05), u), band(u, 0.04, 0.05) * band(v, 0.45, 0.2))
    elif kind == "mandarin":
        img = rgb((0.05, 0.25, 0.80), u)
        waves = np.sin(u * 42 + 5 * np.sin(v * 14)) * np.sin(v * 22 + 4 * np.sin(u * 17))
        img = mix(img, rgb((1.0, 0.45, 0.05), u), (waves > 0.15) * one)
        img = mix(img, rgb((0.15, 0.85, 0.45), u), (np.abs(waves - 0.15) < 0.07) * one)
    elif kind == "napoleon":
        img = mix(rgb((0.05, 0.35, 0.45), u), rgb((0.20, 0.65, 0.55), u), v)
        maze = np.sin(u * 55 + 6 * np.sin(v * 20)) * np.sin(v * 45 + 5 * np.sin(u * 25))
        img = mix(img, rgb((0.75, 0.90, 0.45), u), (maze > 0.45) * 0.55 * one)
        img = mix(img, rgb((0.10, 0.20, 0.55), u), band(u, 0.5, 0.9) * band(v, 0.95, 0.12) * 0.7)
    elif kind == "grouper":
        img = mix(rgb((0.80, 0.70, 0.55), u), rgb((0.42, 0.25, 0.14), u), v)
        spots = (np.sin(u * 95) * np.sin(v * 50 + u * 30) > 0.5) * one
        img = mix(img, rgb((0.85, 0.25, 0.10), u), spots * 0.85)
    elif kind == "shark":
        img = mix(rgb((0.92, 0.93, 0.94), u), rgb((0.32, 0.38, 0.46), u), np.clip((v - 0.38) / 0.12, 0, 1))
        img = mix(img, rgb((0.03, 0.03, 0.04), u), np.clip((u - 0.955) / 0.02, 0, 1) * 0.9)
    elif kind == "manta":
        img = mix(rgb((0.95, 0.95, 0.95), u), rgb((0.06, 0.07, 0.10), u), np.clip((v - 0.45) / 0.06, 0, 1))
        img = mix(img, rgb((0.9, 0.9, 0.9), u), band(u, 0.25, 0.10) * band(v, 0.85, 0.2) * 0.8)
    else:
        img = rgb((0.6, 0.6, 0.6), u)
    eye = {"shark": (0.09, 0.62, 0.022), "manta": (0.07, 0.6, 0.02), "napoleon": (0.13, 0.66, 0.035),
           "grouper": (0.12, 0.68, 0.035)}.get(kind, (0.11, 0.60, 0.045))
    img = add_eye(img, u, v, *eye)
    img = img * (0.80 + 0.20 * np.clip(v * 1.6, 0, 1))[..., None]      # slightly darker belly edge
    return save_png(f"fish_{kind}", img)


# ----------------------------------------------------------------------------- mesh helpers

class Mesh:
    """Collects vertices with per-vertex UV; writes OBJ in the robot/world frame (x, -y, -z)."""

    def __init__(self):
        self.bm = bmesh.new()
        self.uv = {}

    def vert(self, co, uv):
        v = self.bm.verts.new(co)
        self.uv[v] = uv
        return v

    def face(self, vs, two_sided=False):
        try:
            self.bm.faces.new(vs)
        except ValueError:
            return
        if two_sided:
            back = [self.vert(v.co.copy(), self.uv[v]) for v in reversed(vs)]
            self.bm.faces.new(back)

    def tube(self, pts, radii, seg, uvfn, cap=True):
        rings = []
        for i, (p, r) in enumerate(zip(pts, radii)):
            p = Vector(p)
            d = (Vector(pts[min(i + 1, len(pts) - 1)]) - Vector(pts[max(i - 1, 0)])).normalized()
            a = d.orthogonal().normalized()
            b = d.cross(a)
            rings.append([self.vert(p + (a * math.cos(2 * math.pi * k / seg) + b * math.sin(2 * math.pi * k / seg)) * r,
                                    uvfn(p, i, k)) for k in range(seg)])
        for r0, r1 in zip(rings, rings[1:]):
            for k in range(seg):
                self.face([r0[k], r0[(k + 1) % seg], r1[(k + 1) % seg], r1[k]])
        if cap:
            self.face(list(rings[-1]))
            self.face(list(reversed(rings[0])))

    def finish(self):
        bmesh.ops.triangulate(self.bm, faces=self.bm.faces[:])
        self.bm.normal_update()
        return self

    def write_obj(self, path):
        vs = list(self.bm.verts)
        idx = {v: i + 1 for i, v in enumerate(vs)}
        with open(path, "w", encoding="ascii") as f:
            f.write("# generated by tools/gen_coral_reef_blender.py (frame: X fwd, Y right, Z down)\n")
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

    def to_object(self, name, image, x_off):
        me = bpy.data.meshes.new(name)
        uvl = self.bm.loops.layers.uv.new("UVMap")
        for fc in self.bm.faces:
            fc.smooth = True
            for lp in fc.loops:
                lp[uvl].uv = self.uv[lp.vert]
        self.bm.to_mesh(me)
        ob = bpy.data.objects.new(name, me)
        ob.location.x = x_off
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = image
        mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        me.materials.append(mat)
        bpy.context.scene.collection.objects.link(ob)


def hfrac(height):
    return lambda p, i, k: (0.5 + 0.4 * math.sin(k * 1.7 + i), min(0.98, max(0.02, p.z / height)))


# ----------------------------------------------------------------------------- corals (unit ~1 m tall, base at z=0)

def coral_branching(rng):
    m, H = Mesh(), 1.0

    def grow(p, d, length, r, depth):
        q = p + d * length
        m.tube([p, (p + q) / 2 + Vector((rng.uniform(-.03, .03), rng.uniform(-.03, .03), 0)), q],
               [r, r * 0.85, r * 0.68], 6, hfrac(H), cap=depth == 0)
        if depth == 0:
            return
        for _ in range(rng.choice((2, 2, 3))):
            nd = (d + Vector((rng.uniform(-.8, .8), rng.uniform(-.8, .8), rng.uniform(0.1, 0.6)))).normalized()
            grow(q, nd, length * rng.uniform(0.62, 0.8), r * 0.68, depth - 1)

    for _ in range(4):
        d0 = Vector((rng.uniform(-.5, .5), rng.uniform(-.5, .5), 1)).normalized()
        grow(Vector((rng.uniform(-.1, .1), rng.uniform(-.1, .1), 0)), d0, 0.30, 0.05, 3)
    return m.finish()


def coral_brain(rng):
    m = Mesh()
    res = bmesh.ops.create_icosphere(m.bm, subdivisions=4, radius=0.5)
    off = Vector((rng.uniform(0, 9), rng.uniform(0, 9), rng.uniform(0, 9)))
    for v in res["verts"]:
        n = v.co.normalized()
        groove = math.sin(14 * noise.noise(n * 2.2 + off) + 6 * n.x) * 0.022
        v.co = n * (0.5 + 0.06 * noise.noise(n * 1.5 + off) + groove)
        v.co.z = v.co.z * 0.72 + 0.30
        m.uv[v] = (0.5 + 0.5 * n.x, min(0.98, max(0.02, 0.5 + groove * 18)))
    return m.finish()


def coral_table(rng):
    m = Mesh()
    m.tube([(0, 0, 0), (0.02, 0, 0.3), (0, 0.02, 0.55)], [0.13, 0.08, 0.16], 8, lambda p, i, k: (0.5, 0.1 + 0.1 * i))
    seg, rings = 28, 5
    grid = []
    for j in range(rings + 1):
        rr = 0.75 * j / rings
        row = []
        for k in range(seg):
            a = 2 * math.pi * k / seg
            wob = 1 + 0.12 * math.sin(a * 5 + rng.random()) * (j / rings)
            row.append(m.vert((rr * wob * math.cos(a), rr * wob * math.sin(a),
                               0.58 + 0.10 * (j / rings) ** 2 + 0.015 * math.sin(a * 9)), (k / seg, 0.25 + 0.7 * j / rings)))
        grid.append(row)
    for j in range(rings):
        for k in range(seg):
            m.face([grid[j][k], grid[j][(k + 1) % seg], grid[j + 1][(k + 1) % seg], grid[j + 1][k]], two_sided=True)
    return m.finish()


def coral_tubes(rng):
    m = Mesh()
    for _ in range(rng.randint(5, 8)):
        x, y = rng.uniform(-.28, .28), rng.uniform(-.28, .28)
        h, r = rng.uniform(0.45, 1.0), rng.uniform(0.07, 0.12)
        lean = Vector((x * 0.5, y * 0.5, 0))
        pts = [Vector((x, y, 0)), Vector((x, y, h * 0.5)) + lean * 0.5, Vector((x, y, h)) + lean]
        m.tube(pts, [r * 0.7, r, r * 1.15], 10, hfrac(1.0), cap=False)
        m.tube([pts[2], pts[2] - Vector((0, 0, h * 0.35))], [r * 0.95, r * 0.5], 10, lambda p, i, k: (0.5, 0.05), cap=True)
    return m.finish()


def coral_fan(rng):
    m = Mesh()

    def grow(p, ang, length, r, depth):
        q = p + Vector((math.sin(ang) * length, rng.uniform(-.015, .015), math.cos(ang) * length))
        m.tube([p, q], [r, r * 0.75], 4, hfrac(1.1), cap=depth == 0)
        if depth:
            for da in (-0.45, 0.0, 0.45) if depth > 2 else (-0.4, 0.4):
                grow(q, ang + da + rng.uniform(-.12, .12), length * 0.72, r * 0.72, depth - 1)

    grow(Vector((0, 0, 0)), 0.0, 0.30, 0.035, 4)
    return m.finish()


def coral_anemone(rng):
    m = Mesh()
    m.tube([(0, 0, 0), (0, 0, 0.18)], [0.22, 0.26], 12, lambda p, i, k: (0.5, 0.05 + 0.1 * i))
    for _ in range(46):
        a, rr = rng.uniform(0, 2 * math.pi), rng.uniform(0.0, 0.23)
        base = Vector((rr * math.cos(a), rr * math.sin(a), 0.18))
        out = Vector((math.cos(a), math.sin(a), 0)) * (0.12 + rr)
        h = rng.uniform(0.35, 0.6)
        pts = [base, base + out * 0.3 + Vector((0, 0, h * 0.5)), base + out + Vector((0, 0, h))]
        m.tube(pts, [0.022, 0.017, 0.024], 5, lambda p, i, k: (0.5, 0.3 + 0.33 * i))
    return m.finish()


def rock(rng):
    m = Mesh()
    res = bmesh.ops.create_icosphere(m.bm, subdivisions=3, radius=0.5)
    off = Vector((rng.uniform(0, 9), rng.uniform(0, 9), rng.uniform(0, 9)))
    for v in res["verts"]:
        n = v.co.normalized()
        v.co = n * (0.5 + 0.16 * noise.noise(n * 1.3 + off) + 0.05 * noise.noise(n * 4 + off))
        v.co.z = v.co.z * 0.6 + 0.2
        m.uv[v] = (0.5 + 0.5 * n.x, min(0.98, max(0.02, 0.5 + 0.9 * noise.noise(n * 3 + off))))
    return m.finish()


def proxy_blob():
    m = Mesh()
    res = bmesh.ops.create_icosphere(m.bm, subdivisions=1, radius=0.42)
    for v in res["verts"]:
        v.co.z = v.co.z * 0.8 + 0.35
        m.uv[v] = (0.5, 0.5)
    return m.finish()


# ----------------------------------------------------------------------------- fish (unit length 1 m, nose at +x)

FISH = {   # name: (body height / length, width / length, tail size, dorsal height, kind of profile)
    "clown": (0.42, 0.17, 0.20, 0.10, "oval"), "blue_tang": (0.50, 0.12, 0.22, 0.08, "oval"),
    "yellow_tang": (0.60, 0.10, 0.20, 0.13, "disc"), "butterfly": (0.66, 0.09, 0.18, 0.10, "disc"),
    "emperor": (0.60, 0.11, 0.20, 0.10, "disc"), "gramma": (0.30, 0.13, 0.22, 0.07, "oval"),
    "parrot": (0.38, 0.17, 0.26, 0.06, "oval"), "moorish": (0.72, 0.08, 0.18, 0.55, "disc"),
    "mandarin": (0.36, 0.20, 0.24, 0.14, "oval"), "napoleon": (0.50, 0.20, 0.26, 0.07, "hump"),
    "grouper": (0.40, 0.24, 0.24, 0.09, "oval"), "shark": (0.17, 0.14, 0.30, 0.16, "torpedo"),
}


def fish_mesh(kind):
    hr, wr, tail, dorsal, prof = FISH[kind]
    m = Mesh()
    body_end = 0.80                                   # fraction of length that is body; rest is tail fin
    n_s, n_r = 14, 12

    def half_h(t):
        if prof == "disc":
            return hr / 2 * math.sin(math.pi * min(1, t * 1.02)) ** 0.55
        if prof == "torpedo":
            return hr / 2 * (math.sin(math.pi * t ** 0.7) ** 0.6) * (1 - 0.35 * t)
        if prof == "hump":
            return hr / 2 * math.sin(math.pi * t ** 0.62) ** 0.6 * (1 + 0.25 * math.exp(-((t - 0.18) / 0.1) ** 2))
        return hr / 2 * math.sin(math.pi * t ** 0.8) ** 0.62

    zs = [half_h((i + 0.5) / n_s) for i in range(n_s)]
    zmax = max(zs) + dorsal + 0.02

    def uv(x, z):
        return (min(0.999, max(0.001, 0.5 - x)), min(0.98, max(0.02, 0.5 + 0.5 * z / zmax)))

    rings = []
    for i in range(n_s + 1):
        t = i / n_s
        x = 0.5 - t * body_end
        hh = max(0.012, half_h(t)) if 0 < i < n_s else 0.012
        ww = max(0.006, wr / 2 * (hh / (hr / 2)) ** 0.8)
        rings.append([m.vert((x, ww * math.sin(2 * math.pi * k / n_r), hh * math.cos(2 * math.pi * k / n_r)),
                             uv(x, hh * math.cos(2 * math.pi * k / n_r))) for k in range(n_r)])
    for r0, r1 in zip(rings, rings[1:]):
        for k in range(n_r):
            m.face([r0[k], r1[k], r1[(k + 1) % n_r], r0[(k + 1) % n_r]])
    m.face(list(reversed(rings[0])))
    m.face(list(rings[-1]))

    def fin(points):                                   # flat fin in the X-Z plane, visible from both sides
        vs = [m.vert((x, 0.0, z), uv(x, z)) for x, z in points]
        for i in range(1, len(vs) - 1):
            m.face([vs[0], vs[i], vs[i + 1]], two_sided=True)

    xb = 0.5 - body_end
    if prof == "torpedo":                              # shark: tall upper tail lobe, triangular dorsal, pectorals
        fin([(xb + 0.02, 0.0), (xb - 0.20, tail * 0.95), (xb - 0.12, 0.02), (xb - 0.17, -tail * 0.5)])
        fin([(0.10, zs[4] * 0.9), (-0.06, zs[4] + dorsal), (-0.10, zs[6] * 0.9)])
        for s in (1, -1):
            vs = [m.vert(c, uv(c[0], c[2])) for c in ((0.22, s * 0.05, -0.03), (0.02, s * 0.26, -0.07), (0.08, s * 0.05, -0.04))]
            m.face(vs if s > 0 else vs[::-1], two_sided=True)
    else:
        fin([(xb + 0.02, 0.0), (xb - 0.19, tail), (xb - 0.12, 0.0), (xb - 0.19, -tail)])
        top = [(0.5 - (i + 0.5) / n_s * body_end, zs[i] * 0.92) for i in range(3, n_s - 1)]
        crest = [(x - 0.02, z + dorsal * (1.0 if kind != "moorish" else math.exp(-((x - 0.12) / 0.08) ** 2) + 0.12))
                 for x, z in top]
        for a, b, c, d in zip(top, top[1:], crest, crest[1:]):
            vs = [m.vert((p[0], 0.0, p[1]), uv(*p)) for p in (a, b, d, c)]
            m.face(vs, two_sided=True)
        bot = [(0.5 - (i + 0.5) / n_s * body_end, -zs[i] * 0.92) for i in range(7, n_s - 1)]
        for a, b in zip(bot, bot[1:]):
            vs = [m.vert((p[0], 0.0, p[1]), uv(*p)) for p in (a, (a[0] - 0.02, a[1] - dorsal * 0.7), (b[0] - 0.02, b[1] - dorsal * 0.7), b)]
            m.face(vs, two_sided=True)
    return m.finish()


def manta_mesh():
    m = Mesh()
    n = 18

    def uvm(x, z):
        return (min(0.999, max(0.001, 0.5 - x * 0.9)), 0.9 if z >= 0 else 0.1)

    for sign_z, zc in ((1, 0.045), (-1, -0.035)):       # top skin and belly skin as two shells
        rows = []
        for j in range(n + 1):
            y = -0.5 + j / n                              # wing span = 1 (unit), y in [-0.5, 0.5]
            s = abs(y) * 2
            chord = 0.52 * (1 - s) ** 0.75 + 0.02
            sweep = -0.10 * s
            thick = zc * (1 - s) ** 0.6
            row = []
            for i in range(7):
                t = i / 6
                x = sweep + chord * (0.5 - t)
                row.append(m.vert((x, y, thick * math.sin(math.pi * t) ** 0.7 + 0.05 * s ** 2), uvm(x, sign_z)))
            rows.append(row)
        for r0, r1 in zip(rows, rows[1:]):
            for i in range(6):
                q = [r0[i], r0[i + 1], r1[i + 1], r1[i]]
                m.face(q if sign_z > 0 else q[::-1])
    m.tube([(-0.25, 0, 0), (-0.55, 0, 0.0), (-0.85, 0, 0.01)], [0.012, 0.007, 0.002], 4, lambda p, i, k: (0.9, 0.9))
    for s in (1, -1):                                     # cephalic fins
        m.tube([(0.24, s * 0.07, 0), (0.33, s * 0.09, -0.02)], [0.025, 0.012], 5, lambda p, i, k: (0.05, 0.9))
    return m.finish()


# ----------------------------------------------------------------------------- terrain

MOUNDS = [(0.0, 0.0, 2.2, 6.5), (9.0, 6.0, 1.6, 4.5), (8.0, -7.5, 1.8, 5.0), (-6.5, 7.5, 1.2, 4.0),
          (-7.0, -6.0, 1.4, 4.5), (18.0, -1.0, 2.0, 5.5), (26.0, 7.0, 1.5, 5.0), (27.0, -8.0, 1.7, 5.0)]


def height(x, y):
    """Seabed height above the flat sand (m) at world x, y."""
    dx, dy = x - REEF_C[0], y - REEF_C[1]
    h = 0.22 * math.sin(x * 0.31 + 1.3) * math.cos(y * 0.27) + 0.10 * math.sin(x * 0.9 + y * 0.7)
    for mx, my, mh, mr in MOUNDS:
        h += mh * math.exp(-(((dx - mx) ** 2 + (dy - my) ** 2) / (mr * mr)))
    clear = math.exp(-(((x - ROBOT_XY[0]) ** 2 + (y - ROBOT_XY[1]) ** 2) / 9.0))   # keep the start area flat
    return h * (1 - clear)


def terrain_mesh():
    m = Mesh()
    x0, x1, y0, y1, step = -22.0, 62.0, -34.0, 34.0, 0.7
    nx, ny = int((x1 - x0) / step), int((y1 - y0) / step)
    grid = []
    for i in range(nx + 1):
        row = []
        for j in range(ny + 1):
            x, y = x0 + i * step, y0 + j * step
            # Blender frame: world (x, y, depth) -> (x, -y, -depth)
            row.append(m.vert((x, -y, -(SEABED_Z - height(x, y))), (x / 3.0, y / 3.0)))
        grid.append(row)
    for i in range(nx):
        for j in range(ny):
            m.face([grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]][::-1])
    m.bm.normal_update()
    if sum(f.normal.z for f in m.bm.faces) < 0:
        bmesh.ops.reverse_faces(m.bm, faces=m.bm.faces[:])
    return m.finish()


# ----------------------------------------------------------------------------- scenario writers

def static_xml(name, mesh, look, x, y, z, yaw, scale):
    return (f'    <static name="{name}" type="model">\n'
            f'        <physical><mesh filename="reef/mesh/proxy_blob.obj" scale="{scale:.3f}" convex="true"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>\n'
            f'        <visual><mesh filename="reef/mesh/{mesh}.obj" scale="{scale:.3f}"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>\n'
            f'        <material name="Neutral"/><look name="{look}"/>\n'
            f'        <world_transform xyz="{x:.3f} {y:.3f} {z:.3f}" rpy="0.0 0.0 {yaw:.4f}"/>\n'
            f'    </static>\n')


def fish_xml(name, mesh, look, scale, keys):
    s = (f'    <animated name="{name}" type="model" collisions="false">\n'
         f'        <physical><mesh filename="fish/mesh/proxy_box.obj" scale="0.2"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>\n'
         f'        <visual><mesh filename="reef/mesh/{mesh}.obj" scale="{scale:.3f}"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>\n'
         f'        <material name="Neutral"/><look name="{look}"/>\n'
         f'        <trajectory type="catmull-rom" playback="repeat">\n')
    for t, x, y, z, pitch, yaw in keys:
        s += f'            <keypoint time="{t:.2f}" xyz="{x:.3f} {y:.3f} {z:.3f}" rpy="0.0 {pitch:.4f} {yaw:.4f}"/>\n'
    return s + '        </trajectory>\n    </animated>\n'


def loop_path(rng, cx, cy, a, b, alt, speed, phase, off, n=20):
    """Closed loop around (cx, cy); returns keypoints (t, x, y, z, pitch, yaw) with unwrapped yaw."""
    rot = rng.uniform(0, math.pi)
    direction = rng.choice((1, -1))
    w1, w2 = rng.uniform(0.1, 0.3), rng.uniform(0, 6.28)

    def pos(s):
        th = direction * 2 * math.pi * s + phase
        r = 1 + w1 * math.sin(3 * th + w2)
        ex, ey = a * r * math.cos(th), b * r * math.sin(th)
        x = cx + ex * math.cos(rot) - ey * math.sin(rot) + off[0]
        y = cy + ex * math.sin(rot) + ey * math.cos(rot) + off[1]
        ground = SEABED_Z - height(x, y)
        z = ground - alt - 0.6 * math.sin(2 * th + w2) * min(1.0, alt / 2) + off[2]
        return x, y, max(0.9, min(z, ground - 0.45))     # stay under the surface and above the sand

    pts = [pos(i / n) for i in range(n + 1)]
    length = sum(math.dist(p, q) for p, q in zip(pts, pts[1:]))
    period = length / speed
    keys, yaw_prev = [], None
    for i, (x, y, z) in enumerate(pts):
        xa, ya, za = pos((i - 0.3) / n)
        xb, yb, zb = pos((i + 0.3) / n)
        yaw = math.atan2(yb - ya, xb - xa)
        if yaw_prev is not None:
            while yaw - yaw_prev > math.pi:
                yaw -= 2 * math.pi
            while yaw - yaw_prev < -math.pi:
                yaw += 2 * math.pi
        yaw_prev = yaw
        pitch = -math.atan2(-(zb - za), math.hypot(xb - xa, yb - ya)) * 0.6
        keys.append((period * i / n, x, y, z, pitch, yaw))
    return keys


def main():
    rng = random.Random(SEED)
    nrng = np.random.default_rng(SEED)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    (OUT / "mesh").mkdir(parents=True, exist_ok=True)
    (OUT / "texture").mkdir(parents=True, exist_ok=True)

    # textures
    coral_img = {n: coral_texture(n, lo, hi, nrng) for n, (lo, hi) in CORAL_COLORS.items()}
    sand_img = sand_texture(nrng)
    fish_kinds = list(FISH) + ["manta"]
    fish_img = {k: fish_texture(k) for k in fish_kinds}

    # meshes
    stats, x_off = {}, 0.0

    def emit(name, mesh, image):
        nonlocal x_off
        stats[name] = mesh.write_obj(OUT / "mesh" / f"{name}.obj")
        if name != "reef_terrain":
            mesh.to_object(name, image, x_off)
            x_off += 1.6

    coral_makers = {"coral_branching": coral_branching, "coral_brain": coral_brain, "coral_table": coral_table,
                    "coral_tubes": coral_tubes, "coral_fan": coral_fan, "coral_anemone": coral_anemone}
    variants = {}
    for base, fn in coral_makers.items():
        variants[base] = []
        for k in range(3):                                 # three shapes of each coral
            nm = f"{base}_{k}"
            emit(nm, fn(rng), coral_img[list(coral_img)[(k * 3 + len(variants)) % 9]])
            variants[base].append(nm)
    rocks = []
    for k in range(3):
        emit(f"rock_{k}", rock(rng), coral_img["rock"])
        rocks.append(f"rock_{k}")
    emit("proxy_blob", proxy_blob(), coral_img["rock"])
    for k in FISH:
        emit(f"fish_{k}", fish_mesh(k), fish_img[k])
    emit("fish_manta", manta_mesh(), fish_img["manta"])
    emit("reef_terrain", terrain_mesh(), sand_img)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "reef_assets.blend"))

    # looks
    looks = '<?xml version="1.0"?>\n<scenario>\n    <looks>\n'
    looks += '        <look name="reef_sand" gray="1.0" roughness="0.95" metalness="0.0" texture="reef/texture/reef_sand.png"/>\n'
    for n in CORAL_COLORS:
        looks += f'        <look name="reef_{n}" gray="1.0" roughness="0.85" metalness="0.0" texture="reef/texture/coral_{n}.png"/>\n'
    for k in fish_kinds:
        looks += f'        <look name="reef_fish_{k}" gray="1.0" roughness="0.40" metalness="0.05" texture="reef/texture/fish_{k}.png"/>\n'
    looks += '    </looks>\n</scenario>\n'
    (SCN / "reef_looks.scn").write_text(looks, encoding="utf-8", newline="\n")

    # static reef
    st = '<?xml version="1.0"?>\n<scenario>\n'
    st += ('    <static name="ReefTerrain" type="model">\n'
           '        <physical><mesh filename="reef/mesh/reef_terrain.obj" scale="1.0" convex="false"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>\n'
           '        <visual><mesh filename="reef/mesh/reef_terrain.obj" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>\n'
           '        <material name="Neutral"/><look name="reef_sand"/>\n'
           '        <world_transform xyz="0 0 0" rpy="0 0 0"/>\n    </static>\n')
    colors = [c for c in CORAL_COLORS if c != "rock"]
    n_static = 0
    placed = []

    def place(mesh, look, x, y, scale):
        nonlocal st, n_static
        if math.hypot(x - ROBOT_XY[0], y - ROBOT_XY[1]) < 2.6:
            return
        if any(math.hypot(x - px, y - py) < 0.35 * (scale + ps) for px, py, ps in placed):
            return
        placed.append((x, y, scale))
        z = SEABED_Z - height(x, y) + 0.04 * scale
        st += static_xml(f"Reef_{n_static:03d}_{mesh}", mesh, look, x, y, z, rng.uniform(-3.14, 3.14), scale)
        n_static += 1

    for mx, my, mh, mr in MOUNDS:
        for _ in range(int(30 * mr / 5)):
            ang, rad = rng.uniform(0, 6.283), abs(rng.gauss(0, mr * 0.55))
            x, y = REEF_C[0] + mx + rad * math.cos(ang), REEF_C[1] + my + rad * math.sin(ang)
            base = rng.choice(list(variants))
            sc = {"coral_branching": (0.7, 1.9), "coral_brain": (0.6, 2.2), "coral_table": (0.8, 2.4),
                  "coral_tubes": (0.6, 1.5), "coral_fan": (0.8, 2.0), "coral_anemone": (0.5, 1.2)}[base]
            place(rng.choice(variants[base]), f"reef_{rng.choice(colors)}", x, y, rng.uniform(*sc))
    for _ in range(45):
        x, y = rng.uniform(-8, 50), rng.uniform(-20, 20)
        place(rng.choice(rocks), "reef_rock", x, y, rng.uniform(0.5, 2.6))
    for _ in range(30):
        x, y = rng.uniform(-6, 48), rng.uniform(-18, 18)
        base = rng.choice(list(variants))
        place(rng.choice(variants[base]), f"reef_{rng.choice(colors)}", x, y, rng.uniform(0.5, 1.2))
    st += '</scenario>\n'
    (SCN / "reef_static.scn").write_text(st, encoding="utf-8", newline="\n")

    # fish
    fx, n_fish = '<?xml version="1.0"?>\n<scenario>\n', 0
    small = {"clown": 0.30, "blue_tang": 0.42, "yellow_tang": 0.38, "butterfly": 0.36, "emperor": 0.50,
             "gramma": 0.26, "parrot": 0.70, "moorish": 0.40, "mandarin": 0.28}
    for kind, length in small.items():
        for school in range(2):
            mx, my, mh, mr = rng.choice(MOUNDS)
            cx, cy = REEF_C[0] + mx, REEF_C[1] + my
            a, b = rng.uniform(0.5, 1.2) * mr, rng.uniform(0.4, 1.0) * mr
            alt, speed = rng.uniform(1.0, 3.2) + mh * 0.5, rng.uniform(0.35, 0.8)
            ph0 = rng.uniform(0, 6.28)
            for i in range(8):
                off = (rng.uniform(-.7, .7), rng.uniform(-.7, .7), rng.uniform(-.5, .5))
                keys = loop_path(random.Random(SEED * 1000 + n_fish // 8 * 8 + school), cx, cy, a, b, alt, speed,
                                 ph0 + i * 0.09 + rng.uniform(-.03, .03), off)
                fx += fish_xml(f"ReefFish_{kind}_{school}{i}", f"fish_{kind}", f"reef_fish_{kind}",
                               length * rng.uniform(0.85, 1.2), keys)
                n_fish += 1
    big = [("napoleon", 1.5, 2), ("grouper", 1.25, 2), ("shark", 2.3, 3), ("manta", 3.0, 2)]
    for kind, size, count in big:
        for i in range(count):
            mx, my, mh, mr = rng.choice(MOUNDS)
            alt = {"napoleon": 2.2, "grouper": 1.4, "shark": 4.0, "manta": 6.0}[kind] + rng.uniform(0, 1.5)
            keys = loop_path(rng, REEF_C[0] + mx * 0.6, REEF_C[1] + my * 0.6, rng.uniform(9, 16), rng.uniform(7, 12),
                             alt, {"napoleon": 0.5, "grouper": 0.3, "shark": 1.1, "manta": 0.8}[kind],
                             rng.uniform(0, 6.28), (0, 0, 0), n=24)
            fx += fish_xml(f"ReefBig_{kind}_{i}", f"fish_{kind}", f"reef_fish_{kind}", size * rng.uniform(0.9, 1.15), keys)
            n_fish += 1
    fx += '</scenario>\n'
    (SCN / "reef_fish.scn").write_text(fx, encoding="utf-8", newline="\n")

    # top-level scenarios
    import re
    for suffix, src in (("", "mola_auv_inspection.scn"), ("_rov", "mola_auv_inspection_rov.scn")):
        robot = f"mola_auv_reef{suffix}.scn"                   # same robot, start pose moved to the shallow reef
        rs = (SCN / src).read_text(encoding="utf-8")
        rs, nsub = re.subn(r'<world_transform rpy="[^"]*" xyz="[^"]*"/>',
                           f'<world_transform rpy="0.0 0.0 0.0" xyz="{ROBOT_XY[0]} {ROBOT_XY[1]} {ROBOT_Z}"/>', rs, count=1)
        assert nsub == 1, "robot world_transform not found"
        (SCN / robot).write_text(rs, encoding="utf-8", newline="\n")
        top = f'''<?xml version="1.0"?>
<scenario>
    <!-- Coral reef showcase (tools/gen_coral_reef_blender.py): clear water, bright sun, {n_static} corals/rocks,
         {n_fish} fish on looping paths. Not a pipeline-inspection scene: there is no pipe and no defect. -->
    <environment>
        <ned latitude="41.7777" longitude="3.0333"/>
        <ocean>
            <water density="1031.0" jerlov="0.0"/>
            <waves height="0.0"/>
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
    <include file="$(find mola_auv_sim)/scenarios/inspection_looks.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/reef_looks.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/reef_static.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/reef_fish.scn"/>
    <include file="$(find mola_auv_sim)/scenarios/{robot}"/>
</scenario>
'''
        (SCN / f"coral_reef{suffix}.scn").write_text(top, encoding="utf-8", newline="\n")

    tv = sum(v for v, _ in stats.values())
    print(f"[REEF] {len(stats)} meshes ({tv} verts), {len(coral_img) + len(fish_img) + 1} textures, "
          f"{n_static} static corals/rocks, {n_fish} fish -> {OUT}")
    for k in ("reef_terrain", "coral_branching_0", "coral_brain_0", "fish_clown", "fish_shark", "fish_manta"):
        print(f"[REEF]   {k}: {stats[k][0]} verts, {stats[k][1]} tris")


if __name__ == "__main__":
    main()
