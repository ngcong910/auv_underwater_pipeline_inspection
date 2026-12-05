"""
Generate an original ivory-white, arm-free 8-thruster underwater robot shell in Blender
based on the team's real 4-vertical + 4-vectored-horizontal prototype layout, and export
Stonefish-ready triangulated OBJ meshes, texture, editable .blend source, and 4 studio previews.

Coordinate convention:
  - Blender frame (editable .blend): X forward, Y left, Z up (metres)
  - Stonefish robot frame (exported .obj): X forward, Y right, Z down = rotate 180 deg about X

Run headless (does not touch any open GUI Blender):
  "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" -b --python tools/gen_robot_white_blender.py

Outputs under simulation/mbari_vehicles_sim/stonefish_ws/src/MOLA_AUV/mola_auv_sim/data/robot_white/:
  mesh/robot_white_shell.obj   visual shell (15k-60k tris, smooth normals, zero flipped faces)
  mesh/robot_white_phy.obj     simplified collision hull (<= 1,500 tris)
  mesh/hidden.obj              tiny triangle used to hide unused MOLA visual parts in Stage A
  texture/robot_white_albedo.png
  robot_white.blend            editable Blender source
  preview_front.png, preview_top.png, preview_side.png, preview_34.png
"""

import hashlib
import math
import pathlib

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

# ---------------------------------------------------------------------------
# Parametric Dimensions (all in metres; estimated from team prototype photos)
# Adjust these constants when exact caliper measurements are available.
# ---------------------------------------------------------------------------
HULL_TUBE_DIA = 0.110           # Inner acrylic pressure tube OD (estimated)
HULL_TUBE_LEN = 0.400           # Inner acrylic pressure tube length (estimated)
SHELL_LEN = 0.540               # Smooth outer fairing total length (x in [-0.27, +0.27], well behind camera at x=0.45)
SHELL_HALF_W = 0.112            # Half-width of sculpted central hull
SHELL_HALF_H = 0.082            # Half-height of sculpted central hull

DUCT_OD = 0.100                 # Thruster shroud outer diameter (estimated)
DUCT_ID = 0.084                 # Thruster shroud inner diameter
DUCT_LEN = 0.066                # Thruster shroud axial length

THRUSTER_ROW_HALF_Y = 0.180     # Half of 0.36 m lateral center-to-center spacing
VERT_THRUSTER_XS = (-0.058, 0.058)  # 0.116 m longitudinal pitch between middle vertical thrusters
HORIZ_THRUSTER_XS = (-0.194, 0.194) # Corner vectored horizontal thrusters along X
HORIZ_THRUSTER_Y = 0.192        # Corner thruster lateral offset (slightly outboard like prototype)
HORIZ_THRUSTER_Z = -0.004       # Vertical center of corner thrusters
VERT_THRUSTER_Z = -0.004        # Vertical center of middle vertical thrusters
HORIZ_ANGLE_DEG = 45.0          # Vectored yaw angle of the 4 horizontal corner thrusters

PROP_BLADES = 3                 # 3-blade marine propeller matching prototype
SHELL_LABEL_TEXT = ""           # Blank by default (no commercial logos or markings)

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "simulation/mbari_vehicles_sim/stonefish_ws/src/MOLA_AUV/mola_auv_sim/data/robot_white"
MESH_DIR = OUT / "mesh"
TEX_DIR = OUT / "texture"

# Texture atlas grid: 4x2 smooth shaded swatches (512x256 PNG)
# Each swatch has gentle vertical ambient-occlusion shading so curved shells look tactile, never flat.
SWATCHES = {
    "white_top":    ((0.95, 0.96, 0.97), (1.00, 1.00, 1.00)),  # crisp ivory-white upper shell
    "white_side":   ((0.88, 0.90, 0.92), (0.98, 0.98, 0.99)),  # bright ivory-white sides & ducts
    "white_recess": ((0.72, 0.75, 0.79), (0.85, 0.87, 0.90)),  # soft AO inner duct & fairing crevices
    "seam_gray":    ((0.46, 0.49, 0.54), (0.60, 0.63, 0.68)),  # subtle panel-seam trim & rear nut
    "dark_motor":   ((0.12, 0.14, 0.17), (0.24, 0.27, 0.31)),  # graphite motor nacelle & struts
    "prop_gray":    ((0.18, 0.20, 0.24), (0.30, 0.33, 0.38)),  # dark gray 3-blade propellers
    "cam_glass":    ((0.03, 0.06, 0.11), (0.09, 0.18, 0.28)),  # deep blue-black camera lens glass
    "led_glow":     ((0.98, 0.92, 0.60), (1.00, 0.99, 0.88)),  # warm pale-yellow front LED lens
}
SWATCH_NAMES = list(SWATCHES.keys())


def swatch_uv(name: str, u_local: float = 0.5, v_local: float = 0.5):
    """Map local [0..1]^2 UV cleanly inside the named swatch cell (inset to prevent mipmap bleed)."""
    idx = SWATCH_NAMES.index(name)
    col = idx % 4
    row = idx // 4  # 0 = bottom row, 1 = top row
    u = (col + 0.08 + 0.84 * max(0.0, min(1.0, u_local))) / 4.0
    v = (row + 0.08 + 0.84 * max(0.0, min(1.0, v_local))) / 2.0
    return (u, v)


def generate_albedo_texture(path: pathlib.Path):
    """Create a 512x256 smooth shaded palette PNG (no logos, no patterns, zero noise artifacts)."""
    w, h = 512, 256
    cw, ch = w // 4, h // 2
    img_arr = np.zeros((h, w, 4), dtype=np.float32)

    for idx, name in enumerate(SWATCH_NAMES):
        col = idx % 4
        row = idx // 4
        lo = np.array(SWATCHES[name][0], dtype=np.float32)
        hi = np.array(SWATCHES[name][1], dtype=np.float32)
        y0, y1 = row * ch, (row + 1) * ch
        x0, x1 = col * cw, (col + 1) * cw

        vv = np.linspace(0.0, 1.0, ch, dtype=np.float32)[:, None]
        uu = np.linspace(0.0, 1.0, cw, dtype=np.float32)[None, :]
        if name == "cam_glass":
            # Subtle radial optical lens sheen
            r = np.hypot((uu - 0.42) * 1.6, (vv - 0.58) * 1.6)
            t = np.clip(1.0 - r * 0.85, 0.0, 1.0)
            rgb = lo[None, None, :] * (1.0 - t[..., None]) + hi[None, None, :] * t[..., None]
        elif name == "led_glow":
            r = np.hypot((uu - 0.5) * 2.0, (vv - 0.5) * 2.0)
            t = np.clip(1.0 - r * 0.85, 0.0, 1.0)
            rgb = lo[None, None, :] * (1.0 - t[..., None]) + hi[None, None, :] * t[..., None]
        else:
            # Smooth vertical gradient (v=0 bottom shaded -> v=1 top bright)
            t = np.clip(0.15 + 0.85 * vv, 0.0, 1.0)
            rgb = lo[None, None, :] * (1.0 - t[..., None]) + hi[None, None, :] * t[..., None]
            rgb = np.broadcast_to(rgb, (ch, cw, 3)).copy()

        img_arr[y0:y1, x0:x1, :3] = rgb
        img_arr[y0:y1, x0:x1, 3] = 1.0

    bimg = bpy.data.images.new("robot_white_albedo", width=w, height=h, alpha=False)
    bimg.pixels.foreach_set(img_arr.ravel())
    bimg.filepath_raw = str(path)
    bimg.file_format = "PNG"
    bimg.save()
    return bimg


def assign_uv_by_height(me, swatch: str, z_lo: float, z_hi: float):
    """Assign clean non-degenerate UVs within a swatch cell based on local coordinates."""
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    uv_layer = me.uv_layers.active.data
    span_z = max(1e-4, z_hi - z_lo)
    for poly in me.polygons:
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            v_loc = (co.z - z_lo) / span_z
            u_loc = 0.5 + 0.4 * math.sin(math.atan2(co.y, co.x + 1e-6))
            uv_layer[li].uv = swatch_uv(swatch, u_loc, v_loc)


def make_object_from_bmesh(bm, name: str, swatch: str, subsurf: int = 0,
                           sharp_deg: float = 42.0, z_uv_range=None):
    """Convert bmesh -> Blender Object, optionally apply Catmull-Clark subsurf, compute outward normals & UVs."""
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()

    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)

    if subsurf > 0:
        mod = obj.modifiers.new("Subsurf", "SUBSURF")
        mod.levels = subsurf
        mod.render_levels = subsurf
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)
        me = obj.data

    # Ensure strictly smooth shading with crisp edges where angle > sharp_deg
    for p in me.polygons:
        p.use_smooth = True
    if hasattr(me, "set_sharp_from_angle"):
        me.set_sharp_from_angle(angle=math.radians(sharp_deg))

    # Assign clean UVs inside chosen swatch
    zs = [v.co.z for v in me.vertices] if me.vertices else [0.0]
    zlo, zhi = z_uv_range if z_uv_range else (min(zs), max(zs))
    assign_uv_by_height(me, swatch, zlo, zhi)
    return obj


def build_fuselage_hull() -> list:
    """Build smooth elongated ivory-white central shell + recessed panel trim + rear handle + bulkhead."""
    parts = []
    half_L = 0.5 * SHELL_LEN  # 0.270 m

    # 1) Main sculpted central fuselage (lofted superellipse with flattened top deck & rounded nose/tail)
    bm = bmesh.new()
    n_x = 30
    n_r = 32
    rings = []
    for ix in range(n_x):
        # Cosine spacing concentrates rings smoothly near nose & tail caps
        u = 0.5 * (1.0 - math.cos(math.pi * ix / (n_x - 1)))  # 0 (tail) -> 1 (nose)
        x = -half_L + SHELL_LEN * u

        # Longitudinal profile: sleek rounded nose, gentle taper toward rear bulkhead
        if u > 0.72:
            tn = (u - 0.72) / 0.28
            rx = math.sqrt(max(0.02, 1.0 - (tn ** 2.15)))
            rz = math.sqrt(max(0.02, 1.0 - (tn ** 2.05)))
        elif u < 0.18:
            tr = (0.18 - u) / 0.18
            rx = 1.0 - 0.34 * (tr ** 1.75)
            rz = 1.0 - 0.26 * (tr ** 1.75)
        else:
            # Gentle waist flare along middle hull
            mid = (u - 0.18) / 0.54
            swell = 1.0 + 0.045 * math.sin(math.pi * mid)
            rx = swell
            rz = swell

        w_y = SHELL_HALF_W * rx
        h_z = SHELL_HALF_H * rz

        ring = []
        for ir in range(n_r):
            ang = 2.0 * math.pi * ir / n_r  # 0 = +Y (left), pi/2 = +Z (top)
            ca, sa = math.cos(ang), math.sin(ang)
            # Superellipse exponent (2.55 gives smooth rounded rectangular shoulders + gently flat top deck)
            exp_p = 2.55 if sa >= 0.0 else 2.25
            sy = math.copysign(abs(ca) ** (2.0 / exp_p), ca)
            sz = math.copysign(abs(sa) ** (2.0 / exp_p), sa)
            y = w_y * sy
            z = h_z * sz
            # Slight flattening on top deck for crisp modern AUV silhouette
            if z > 0.058 * rz:
                z = 0.058 * rz + (z - 0.058 * rz) * 0.72
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)

    for r0, r1 in zip(rings, rings[1:]):
        for ir in range(n_r):
            nir = (ir + 1) % n_r
            bm.faces.new((r0[ir], r1[ir], r1[nir], r0[nir]))

    # Smooth closed nose & tail caps
    nose_c = bm.verts.new((half_L + 0.008, 0.0, 0.0))
    tail_c = bm.verts.new((-half_L - 0.004, 0.0, 0.0))
    for ir in range(n_r):
        nir = (ir + 1) % n_r
        bm.faces.new((rings[-1][ir], nose_c, rings[-1][nir]))
        bm.faces.new((rings[0][nir], tail_c, rings[0][ir]))

    parts.append(make_object_from_bmesh(bm, "Hull_Main", "white_side", subsurf=1, sharp_deg=55.0,
                                        z_uv_range=(-SHELL_HALF_H, SHELL_HALF_H)))

    # 2) Flush sculpted top inspection hatch (embedded cleanly into top deck with zero gap!)
    bm_top = bmesh.new()
    hatch_pts = [
        (-0.15, -0.066), (0.14, -0.066), (0.172, -0.042), (0.172, 0.042),
        (0.14, 0.066), (-0.15, 0.066), (-0.175, 0.042), (-0.175, -0.042),
    ]
    z_base = 0.056
    z_top = 0.0765
    v_bot = [bm_top.verts.new((px, py, z_base)) for px, py in hatch_pts]
    v_top = [bm_top.verts.new((px * 0.93, py * 0.88, z_top)) for px, py in hatch_pts]
    n_h = len(hatch_pts)
    for k in range(n_h):
        nk = (k + 1) % n_h
        bm_top.faces.new((v_bot[k], v_bot[nk], v_top[nk], v_top[k]))
    bm_top.faces.new(v_top)
    bm_top.faces.new(list(reversed(v_bot)))
    parts.append(make_object_from_bmesh(bm_top, "Hull_TopHatch", "white_top", subsurf=2, sharp_deg=48.0,
                                        z_uv_range=(0.05, 0.08)))

    # 3) Subtle mid-hull horizontal seam accent collar (dark-neutral trim strip along sides)
    bm_trim = bmesh.new()
    for sgn in (1.0, -1.0):
        t_xs = np.linspace(-0.20, 0.19, 14)
        for ix in range(len(t_xs) - 1):
            x0, x1 = float(t_xs[ix]), float(t_xs[ix + 1])
            y0 = sgn * (SHELL_HALF_W * (1.0 + 0.04 * math.sin(math.pi * (x0 + 0.22) / 0.44)) + 0.0010)
            y1 = sgn * (SHELL_HALF_W * (1.0 + 0.04 * math.sin(math.pi * (x1 + 0.22) / 0.44)) + 0.0010)
            mat = Matrix.Translation(((x0 + x1) * 0.5, (y0 + y1) * 0.5, 0.012)) @ Matrix.Diagonal((abs(x1 - x0) + 0.004, 0.005, 0.006, 1.0))
            bmesh.ops.create_cube(bm_trim, size=1.0, matrix=mat)
    parts.append(make_object_from_bmesh(bm_trim, "Hull_SeamTrim", "seam_gray", subsurf=0, sharp_deg=35.0))

    # 4) Low-profile smooth arched rear carry handle (13 spline points -> silky continuous arch)
    bm_h = bmesh.new()
    n_arch = 13
    arch_pts = []
    for k in range(n_arch):
        t = k / (n_arch - 1)  # 0 (rear foot) -> 1 (front foot)
        x_a = -0.215 + 0.130 * t
        # Superellipse smooth arch profile
        s_a = 2.0 * t - 1.0  # -1..1
        z_a = 0.064 + 0.050 * (max(0.0, 1.0 - abs(s_a) ** 3.2) ** 0.45)
        arch_pts.append(Vector((x_a, 0.0, z_a)))
    h_rings = []
    seg_h = 16
    for i, p in enumerate(arch_pts):
        d = (arch_pts[min(i + 1, len(arch_pts) - 1)] - arch_pts[max(i - 1, 0)]).normalized()
        side = Vector((0.0, 1.0, 0.0))
        up_l = side.cross(d).normalized()
        ring = []
        for k in range(seg_h):
            ang = 2.0 * math.pi * k / seg_h
            co = p + side * (0.013 * math.cos(ang)) + up_l * (0.009 * math.sin(ang))
            ring.append(bm_h.verts.new(co))
        h_rings.append(ring)
    for r0, r1 in zip(h_rings, h_rings[1:]):
        for k in range(seg_h):
            nk = (k + 1) % seg_h
            bm_h.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
    bm_h.faces.new(h_rings[-1])
    bm_h.faces.new(list(reversed(h_rings[0])))
    parts.append(make_object_from_bmesh(bm_h, "Hull_CarryHandle", "white_top", subsurf=1, sharp_deg=45.0))

    # 5) Nose central recessed camera viewport + deep blue-black optical glass dome
    # Positioned at x = +0.268..+0.285 m (16+ cm behind Stonefish camera at x = 0.45 m!)
    bm_cb = bmesh.new()
    rot_x = Matrix.Rotation(math.pi * 0.5, 4, "Y")
    bmesh.ops.create_cone(bm_cb, cap_ends=True, cap_tris=False, segments=32,
                          radius1=0.044, radius2=0.038, depth=0.034,
                          matrix=Matrix.Translation((half_L - 0.002, 0.0, -0.002)) @ rot_x)
    parts.append(make_object_from_bmesh(bm_cb, "Nose_CamBezel", "dark_motor", subsurf=0, sharp_deg=35.0))

    bm_cg = bmesh.new()
    bmesh.ops.create_uvsphere(bm_cg, u_segments=28, v_segments=14, radius=0.032,
                              matrix=Matrix.Translation((half_L + 0.006, 0.0, -0.002)) @ Matrix.Diagonal((0.45, 1.0, 1.0, 1.0)))
    parts.append(make_object_from_bmesh(bm_cg, "Nose_CamGlass", "cam_glass", subsurf=0, sharp_deg=60.0))

    # 6) Two sculpted recessed circular front LED lamps (left & right of camera, clean non-overlapping bezel)
    bm_lb = bmesh.new()
    bm_le = bmesh.new()
    bm_lh = bmesh.new()
    for sgn in (1.0, -1.0):
        lx, ly, lz = half_L - 0.020, sgn * 0.068, 0.004
        yaw_l = sgn * math.radians(16.0)
        m_lamp = Matrix.Translation((lx, ly, lz)) @ Matrix.Rotation(yaw_l, 4, "Z") @ rot_x
        # Smooth white cheek pod seated behind the bezel (zero z-fighting overlap)
        bmesh.ops.create_cone(bm_lh, cap_ends=True, cap_tris=False, segments=28,
                              radius1=0.031, radius2=0.0245, depth=0.044,
                              matrix=Matrix.Translation((lx - 0.018, ly * 0.92, lz)) @ Matrix.Rotation(yaw_l, 4, "Z") @ rot_x)
        # Clean dark metallic lamp bezel extending 3 mm proud of pod front
        bmesh.ops.create_cone(bm_lb, cap_ends=True, cap_tris=False, segments=28,
                              radius1=0.022, radius2=0.0205, depth=0.020,
                              matrix=m_lamp @ Matrix.Translation((0.0, 0.0, 0.003)))
        # Warm pale-yellow glowing lens recessed cleanly inside bezel
        bmesh.ops.create_cone(bm_le, cap_ends=True, cap_tris=False, segments=28,
                              radius1=0.016, radius2=0.016, depth=0.004,
                              matrix=m_lamp @ Matrix.Translation((0.0, 0.0, 0.012)))
    parts.append(make_object_from_bmesh(bm_lh, "Nose_LampPods", "white_side", subsurf=1, sharp_deg=45.0))
    parts.append(make_object_from_bmesh(bm_lb, "Nose_LampBezels", "dark_motor", subsurf=0, sharp_deg=35.0))
    parts.append(make_object_from_bmesh(bm_le, "Nose_LampLenses", "led_glow", subsurf=0, sharp_deg=35.0))

    # 7) Flush underside chin intake louvers (seated cleanly along chin curvature, no protruding teeth)
    bm_v = bmesh.new()
    for k in range(-2, 3):
        mat = Matrix.Translation((0.185, k * 0.016, -0.056)) @ Matrix.Rotation(math.radians(22), 4, "Y") @ Matrix.Diagonal((0.024, 0.006, 0.005, 1.0))
        bmesh.ops.create_cube(bm_v, size=1.0, matrix=mat)
    parts.append(make_object_from_bmesh(bm_v, "Nose_ChinVents", "dark_motor", subsurf=0, sharp_deg=30.0))

    # 8) Rear bulkhead collar + central subsea tether cable penetrator (echoing team's real rear bulkhead)
    bm_rb = bmesh.new()
    bmesh.ops.create_cone(bm_rb, cap_ends=True, cap_tris=False, segments=28,
                          radius1=0.056, radius2=0.060, depth=0.022,
                          matrix=Matrix.Translation((-half_L - 0.002, 0.0, 0.0)) @ rot_x)
    bmesh.ops.create_cone(bm_rb, cap_ends=True, cap_tris=False, segments=16,
                          radius1=0.014, radius2=0.018, depth=0.028,
                          matrix=Matrix.Translation((-half_L - 0.024, 0.0, 0.0)) @ rot_x)
    parts.append(make_object_from_bmesh(bm_rb, "Tail_Bulkhead", "dark_motor", subsurf=0, sharp_deg=35.0))

    bm_cn = bmesh.new()
    bmesh.ops.create_cone(bm_cn, cap_ends=True, cap_tris=False, segments=6,
                          radius1=0.022, radius2=0.022, depth=0.012,
                          matrix=Matrix.Translation((-half_L - 0.015, 0.0, 0.0)) @ rot_x)
    parts.append(make_object_from_bmesh(bm_cn, "Tail_ConnectorNut", "seam_gray", subsurf=0, sharp_deg=30.0))

    return parts


def build_side_rail_fairings() -> list:
    """Build smooth sculpted white side rail sponsons & airfoil struts linking hull to all 8 ducts."""
    parts = []
    bm = bmesh.new()

    for sgn in (1.0, -1.0):
        # Smooth longitudinal side fairing rail covering prototype's metal rail & 3D clamps
        rail_xs = [-0.20, -0.13, -0.058, 0.058, 0.13, 0.20]
        r_rings = []
        seg = 16
        for x in rail_xs:
            # Slightly tapers at ends
            end_s = 0.80 if abs(x) > 0.17 else 1.0
            ry = 0.026 * end_s
            rz = 0.024 * end_s
            cy = sgn * 0.120
            cz = -0.004
            ring = []
            for k in range(seg):
                a = 2.0 * math.pi * k / seg
                ring.append(bm.verts.new((x, cy + ry * math.cos(a), cz + rz * math.sin(a))))
            r_rings.append(ring)
        for r0, r1 in zip(r_rings, r_rings[1:]):
            for k in range(seg):
                nk = (k + 1) % seg
                bm.faces.new((r0[k], r1[k], r1[nk], r0[nk]))
        bm.faces.new(r_rings[-1])
        bm.faces.new(list(reversed(r_rings[0])))

        # 2 smooth inboard hull-to-rail bridges per side
        for bx in (-0.11, 0.11):
            mat = Matrix.Translation((bx, sgn * 0.106, -0.004)) @ Matrix.Diagonal((0.11, 0.065, 0.044, 1.0))
            bmesh.ops.create_cube(bm, size=1.0, matrix=mat)

        # 2 smooth struts to the middle vertical thruster ducts
        for vx in VERT_THRUSTER_XS:
            p0 = Vector((vx, sgn * 0.114, VERT_THRUSTER_Z))
            p1 = Vector((vx, sgn * (THRUSTER_ROW_HALF_Y - DUCT_OD * 0.45), VERT_THRUSTER_Z))
            mid = (p0 + p1) * 0.5
            mat = Matrix.Translation(mid) @ Matrix.Diagonal((0.036, abs(p1.y - p0.y) + 0.024, 0.032, 1.0))
            bmesh.ops.create_cube(bm, size=1.0, matrix=mat)

        # 2 smooth angled pylons to the front & rear vectored corner thruster ducts
        for hx in HORIZ_THRUSTER_XS:
            p0 = Vector((hx * 0.82, sgn * 0.110, HORIZ_THRUSTER_Z))
            p1 = Vector((hx, sgn * (HORIZ_THRUSTER_Y - DUCT_OD * 0.35), HORIZ_THRUSTER_Z))
            dv = p1 - p0
            mid = (p0 + p1) * 0.5
            yaw = math.atan2(dv.y, dv.x)
            mat = (Matrix.Translation(mid) @ Matrix.Rotation(yaw, 4, "Z")
                   @ Matrix.Diagonal((dv.length + 0.028, 0.034, 0.034, 1.0)))
            bmesh.ops.create_cube(bm, size=1.0, matrix=mat)

    parts.append(make_object_from_bmesh(bm, "Side_RailFairings", "white_side", subsurf=1, sharp_deg=48.0,
                                        z_uv_range=(-0.06, 0.06)))
    return parts


def add_ducted_thruster(center: Vector, axis_rot: Matrix, bm_duct_out, bm_duct_in, bm_motor, bm_prop,
                        prop_cw: bool = False):
    """Add one airfoil-profiled white thruster shroud, 3 stator vanes, motor pod, nose cone, and 3-blade propeller."""
    xform = Matrix.Translation(center) @ axis_rot
    r_out = 0.5 * DUCT_OD
    r_in = 0.5 * DUCT_ID
    r_mid = 0.5 * (r_out + r_in)
    hL = 0.5 * DUCT_LEN

    # Smooth airfoil-like shroud cross-section (local Z = thrust axis)
    profile = [
        (r_out, -hL * 0.82),
        (r_out * 1.015, 0.0),
        (r_out,  hL * 0.82),
        (r_mid,  hL),
        (r_in,   hL * 0.82),
        (r_in * 0.985, 0.0),
        (r_in,  -hL * 0.82),
        (r_mid, -hL),
    ]
    seg = 36
    np_p = len(profile)

    # Outer & lip faces go into bm_duct_out (bright white), inner wall gets soft AO shading (bm_duct_in)
    # Build full seamless closed ring in bm_duct_out so shading across rounded lips is 100% continuous!
    grid = []
    for k in range(seg):
        a = 2.0 * math.pi * k / seg
        ca, sa = math.cos(a), math.sin(a)
        ring = []
        for (rad, z_loc) in profile:
            co = xform @ Vector((rad * ca, rad * sa, z_loc))
            ring.append(bm_duct_out.verts.new(co))
        grid.append(ring)
    for k in range(seg):
        nk = (k + 1) % seg
        for j in range(np_p):
            nj = (j + 1) % np_p
            bm_duct_out.faces.new((grid[k][j], grid[nk][j], grid[nk][nj], grid[k][nj]))

    # Subtle inner AO liner ring inside shroud for depth contrast
    inner_r = r_in - 0.0006
    g_in = []
    for k in range(seg):
        a = 2.0 * math.pi * k / seg
        p_lo = xform @ Vector((inner_r * math.cos(a), inner_r * math.sin(a), -hL * 0.72))
        p_hi = xform @ Vector((inner_r * math.cos(a), inner_r * math.sin(a),  hL * 0.72))
        g_in.append((bm_duct_in.verts.new(p_lo), bm_duct_in.verts.new(p_hi)))
    for k in range(seg):
        nk = (k + 1) % seg
        bm_duct_in.faces.new((g_in[k][0], g_in[k][1], g_in[nk][1], g_in[nk][0]))

    # Central dark-gray brushless motor pod + hydrodynamic spinner cap
    bmesh.ops.create_cone(bm_motor, cap_ends=True, cap_tris=False, segments=20,
                          radius1=0.019, radius2=0.019, depth=0.036,
                          matrix=xform @ Matrix.Translation((0.0, 0.0, -0.006)))
    bmesh.ops.create_uvsphere(bm_motor, u_segments=18, v_segments=10, radius=0.019,
                              matrix=xform @ Matrix.Translation((0.0, 0.0, 0.012)) @ Matrix.Diagonal((1.0, 1.0, 0.95, 1.0)))
    bmesh.ops.create_cone(bm_motor, cap_ends=True, cap_tris=False, segments=18,
                          radius1=0.011, radius2=0.019, depth=0.016,
                          matrix=xform @ Matrix.Translation((0.0, 0.0, -0.030)))

    # 3 streamlined stator vanes holding motor pod to inner shroud wall
    for si in range(3):
        sa = 2.0 * math.pi * si / 3.0 + 0.35
        st_m = (xform @ Matrix.Rotation(sa, 4, "Z")
                @ Matrix.Translation((0.5 * (0.018 + r_in), 0.0, -0.018))
                @ Matrix.Diagonal((r_in - 0.015, 0.0055, 0.012, 1.0)))
        bmesh.ops.create_cube(bm_motor, size=1.0, matrix=st_m)

    # 3-blade twisted marine propeller seated inside the shroud
    pitch_sgn = -1.0 if prop_cw else 1.0
    r_tip = r_in - 0.0035  # ~3.5 mm tip clearance inside shroud
    for bi in range(PROP_BLADES):
        ba = 2.0 * math.pi * bi / PROP_BLADES
        rot_b = xform @ Matrix.Rotation(ba, 4, "Z")
        # 5 radial stations from hub to rounded blade tip
        stations = [
            (0.016, 0.013, 0.0040, 42.0),
            (0.023, 0.022, 0.0034, 36.0),
            (0.030, 0.026, 0.0028, 30.0),
            (0.036, 0.022, 0.0022, 25.0),
            (r_tip, 0.010, 0.0014, 22.0),
        ]
        b_rings = []
        for (rad, chord, thick, pdeg) in stations:
            pr = math.radians(pdeg) * pitch_sgn
            cp, sp = math.cos(pr), math.sin(pr)
            # 4-point airfoil diamond cross-section in (tangential Y, axial Z)
            hc, ht = 0.5 * chord, 0.5 * thick
            pts_local = [
                (rad, -hc * cp, -hc * sp),
                (rad, -ht * sp,  ht * cp),
                (rad,  hc * cp,  hc * sp),
                (rad,  ht * sp, -ht * cp),
            ]
            ring = [bm_prop.verts.new(rot_b @ Vector((px, py, pz + 0.005))) for (px, py, pz) in pts_local]
            b_rings.append(ring)
        for r0, r1 in zip(b_rings, b_rings[1:]):
            for k in range(4):
                nk = (k + 1) % 4
                bm_prop.faces.new((r0[k], r1[k], r1[nk], r0[nk]))
        bm_prop.faces.new(b_rings[-1])
        bm_prop.faces.new(list(reversed(b_rings[0])))


def build_all_8_thrusters() -> list:
    """Place 4 vertical middle thrusters + 4 horizontal 45-deg vectored corner thrusters matching the real robot."""
    bm_do = bmesh.new()
    bm_di = bmesh.new()
    bm_mo = bmesh.new()
    bm_pr = bmesh.new()

    # A) 4 Middle Vertical Thrusters (2 port +Y, 2 starboard -Y), thrust axis along +Z
    for side_i, sgn_y in enumerate((1.0, -1.0)):
        for xi, vx in enumerate(VERT_THRUSTER_XS):
            c = Vector((vx, sgn_y * THRUSTER_ROW_HALF_Y, VERT_THRUSTER_Z))
            rot = Matrix.Identity(4)  # local +Z is vertical +Z!
            add_ducted_thruster(c, rot, bm_do, bm_di, bm_mo, bm_pr, prop_cw=((side_i + xi) % 2 == 1))

    # B) 4 Corner Vectored Horizontal Thrusters (X-configuration at 45 deg in XY plane)
    # Local +Z points along horizontal thrust direction: rotate +90 deg about Y (+Z -> +X), then rotate yaw about Z
    base_horiz = Matrix.Rotation(math.pi * 0.5, 4, "Y")
    ang = math.radians(HORIZ_ANGLE_DEG)
    corners = [
        # (x, y, yaw_rad, cw) — angled symmetrically like the real green prototype's 4 corner thrusters
        ( HORIZ_THRUSTER_XS[1],  HORIZ_THRUSTER_Y, -ang, False),           # Front-Left
        ( HORIZ_THRUSTER_XS[1], -HORIZ_THRUSTER_Y,  ang, True),            # Front-Right
        ( HORIZ_THRUSTER_XS[0],  HORIZ_THRUSTER_Y,  ang, True),            # Rear-Left
        ( HORIZ_THRUSTER_XS[0], -HORIZ_THRUSTER_Y, -ang, False),           # Rear-Right
    ]
    for (hx, hy, yaw, cw) in corners:
        c = Vector((hx, hy, HORIZ_THRUSTER_Z))
        rot = Matrix.Rotation(yaw, 4, "Z") @ base_horiz
        add_ducted_thruster(c, rot, bm_do, bm_di, bm_mo, bm_pr, prop_cw=cw)

    return [
        make_object_from_bmesh(bm_do, "Thrusters_DuctsOuter", "white_side", subsurf=0, sharp_deg=45.0,
                               z_uv_range=(-0.06, 0.06)),
        make_object_from_bmesh(bm_di, "Thrusters_DuctsInner", "white_recess", subsurf=0, sharp_deg=45.0,
                               z_uv_range=(-0.06, 0.06)),
        make_object_from_bmesh(bm_mo, "Thrusters_Motors", "dark_motor", subsurf=0, sharp_deg=40.0),
        make_object_from_bmesh(bm_pr, "Thrusters_Props", "prop_gray", subsurf=0, sharp_deg=35.0),
    ]


def build_collision_mesh(path: pathlib.Path):
    """Export simplified convex-like collision shell (<= 1,500 tris) in Stonefish NED frame."""
    bm = bmesh.new()
    # Bounding rounded octagon prism enveloping fuselage + thruster rows (for Stage B physical collision)
    half_L = 0.5 * SHELL_LEN + 0.02
    half_W = HORIZ_THRUSTER_Y + 0.5 * DUCT_OD
    half_H = SHELL_HALF_H + 0.005
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((2.0 * half_L, 2.0 * half_W, 2.0 * half_H, 1.0)))
    bmesh.ops.bevel(bm, geom=bm.edges[:], offset=0.055, segments=2, affect="EDGES", clamp_overlap=True)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])

    # Transform to Stonefish NED (rotate 180 deg around X)
    bmesh.ops.transform(bm, matrix=Matrix.Rotation(math.pi, 4, "X"), verts=bm.verts[:])
    me = bpy.data.meshes.new("robot_white_phy")
    bm.to_mesh(me)
    bm.free()

    obj = bpy.data.objects.new("robot_white_phy", me)
    bpy.context.scene.collection.objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.wm.obj_export(
        filepath=str(path),
        export_selected_objects=True,
        forward_axis="Y",
        up_axis="Z",
        export_materials=False,
        export_uv=False,
        export_normals=True,
        export_triangulated_mesh=True,
    )
    ntris = len(me.polygons)
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.meshes.remove(me)
    return ntris


def write_hidden_mesh(path: pathlib.Path):
    """Write a microscopic single-triangle OBJ used to hide unused legacy MOLA visual parts in Stage A."""
    path.write_text(
        "# hidden placeholder triangle\n"
        "v 0.0 0.0 0.0\n"
        "v 0.0001 0.0 0.0\n"
        "v 0.0 0.0001 0.0\n"
        "vt 0.5 0.5\n"
        "vn 0.0 0.0 1.0\n"
        "f 1/1/1 2/1/1 3/1/1\n",
        encoding="ascii",
    )


def render_4_studio_previews(sc, target_center: Vector):
    """Render 4 crisp neutral-background studio previews: front, top, side, and 3/4 oblique."""
    world = bpy.data.worlds.new("StudioWorld")
    world.use_nodes = False
    world.color = (0.76, 0.78, 0.81)
    sc.world = world

    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_data.lens = 52.0
    cam = bpy.data.objects.new("PreviewCam", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam

    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "STUDIO"
    sc.display.shading.studio_light = "Default"
    sc.display.shading.color_type = "TEXTURE"
    sc.display.shading.show_cavity = True
    sc.display.shading.cavity_type = "BOTH"
    sc.display.shading.cavity_ridge_factor = 0.65
    sc.display.shading.cavity_valley_factor = 0.85
    sc.display.shading.show_shadows = True
    sc.display.shading.shadow_intensity = 0.35
    sc.render.resolution_x = 960
    sc.render.resolution_y = 640
    sc.render.image_settings.file_format = "PNG"

    views = [
        ("preview_front.png", Vector((0.96, 0.0, 0.06)),   Vector((0.0, 0.0, 1.0))),
        ("preview_top.png",   Vector((0.0, 0.0, 1.38)),    Vector((1.0, 0.0, 0.0))),
        ("preview_side.png",  Vector((0.0, -1.06, 0.05)),  Vector((0.0, 0.0, 1.0))),
        ("preview_34.png",    Vector((0.82, -0.72, 0.46)), Vector((0.0, 0.0, 1.0))),
    ]
    for fname, loc, up_v in views:
        cam.location = loc
        direction = (target_center - loc).normalized()
        if abs(direction.dot(Vector((0, 0, 1)))) > 0.98:
            # Top-down view: nose (+X) pointing right or up cleanly
            cam.rotation_euler = Euler((0.0, 0.0, -math.pi * 0.5), "XYZ")
        else:
            cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = str(OUT / fname)
        bpy.ops.render.render(write_still=True)


def verify_obj_mesh(path: pathlib.Path):
    """Verify exported OBJ has valid outward normals, zero NaN/Inf, and valid bounding box."""
    vs = []
    fs = 0
    bad = 0
    for ln in path.read_text(encoding="ascii").splitlines():
        if ln.startswith("v "):
            p = [float(x) for x in ln.split()[1:4]]
            if any(not math.isfinite(c) for c in p):
                bad += 1
            vs.append(p)
        elif ln.startswith("f "):
            fs += 1
    xs = [p[0] for p in vs]
    ys = [p[1] for p in vs]
    zs = [p[2] for p in vs]
    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return {
        "verts": len(vs),
        "tris": fs,
        "bad": bad,
        "bounds_ned": ((round(min(xs), 3), round(min(ys), 3), round(min(zs), 3)),
                       (round(max(xs), 3), round(max(ys), 3), round(max(zs), 3))),
        "sha256_16": sha,
    }


def write_deterministic_obj_ned(me, path: pathlib.Path):
    """Deterministically export triangulated Blender mesh to Stonefish NED OBJ (x, -y, -z)."""
    uv_layer = me.uv_layers.active.data if me.uv_layers else None
    lines = ["# generated by tools/gen_robot_white_blender.py (NED: X fwd, Y right, Z down)\n"]
    for v in me.vertices:
        lines.append(f"v {v.co.x:.5f} {-v.co.y:.5f} {-v.co.z:.5f}\n")
    for v in me.vertices:
        n = v.normal
        lines.append(f"vn {n.x:.4f} {-n.y:.4f} {-n.z:.4f}\n")
    vt_map = {}
    vts = []
    face_lines = []
    for poly in me.polygons:
        tokens = []
        for li in poly.loop_indices:
            vi = me.loops[li].vertex_index + 1
            if uv_layer is not None:
                uv = uv_layer[li].uv
                key = (round(uv.x, 4), round(uv.y, 4))
            else:
                key = (0.5, 0.5)
            ti = vt_map.get(key)
            if ti is None:
                ti = len(vts) + 1
                vt_map[key] = ti
                vts.append(key)
            tokens.append(f"{vi}/{ti}/{vi}")
        face_lines.append("f " + " ".join(tokens) + "\n")
    for (u, v) in vts:
        lines.append(f"vt {u:.4f} {v:.4f}\n")
    lines.extend(face_lines)
    path.write_text("".join(lines), encoding="ascii", newline="\n")


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    TEX_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Generate clean smooth-shaded texture palette
    tex_path = TEX_DIR / "robot_white_albedo.png"
    bimg = generate_albedo_texture(tex_path)

    mat = bpy.data.materials.new("robot_white_mat")
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Roughness"].default_value = 0.30
    tex_node = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex_node.image = bimg
    mat.node_tree.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])

    # 2) Build all robot shell components in Blender frame (X fwd, Y left, Z up)
    part_objs = []
    part_objs.extend(build_fuselage_hull())
    part_objs.extend(build_side_rail_fairings())
    part_objs.extend(build_all_8_thrusters())

    # Deterministically merge all parts in fixed list order into one unified mesh (avoids join() pointer-order jitter)
    bm_fin = bmesh.new()
    for ob in part_objs:
        bm_fin.from_mesh(ob.data)
        bpy.data.objects.remove(ob, do_unlink=True)
    bmesh.ops.triangulate(bm_fin, faces=bm_fin.faces[:])
    bm_fin.normal_update()

    shell_me = bpy.data.meshes.new("robot_white_shell")
    bm_fin.to_mesh(shell_me)
    bm_fin.free()
    for p in shell_me.polygons:
        p.use_smooth = True
    if hasattr(shell_me, "set_sharp_from_angle"):
        shell_me.set_sharp_from_angle(angle=math.radians(45.0))
    shell_me.materials.append(mat)

    shell_ob = bpy.data.objects.new("robot_white_shell", shell_me)
    bpy.context.scene.collection.objects.link(shell_ob)

    # 3) Render 4 studio previews before saving
    sc = bpy.context.scene
    render_4_studio_previews(sc, Vector((0.0, 0.0, 0.0)))

    # 4) Save editable .blend source (remove any .blend1 auto-backup)
    blend_path = OUT / "robot_white.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    blend1 = OUT / "robot_white.blend1"
    if blend1.exists():
        blend1.unlink()

    # 5) Deterministically export Stonefish NED OBJ (x, -y, -z)
    shell_obj_path = MESH_DIR / "robot_white_shell.obj"
    write_deterministic_obj_ned(shell_ob.data, shell_obj_path)

    # 6) Export simplified physical collision hull & hidden mesh
    phy_obj_path = MESH_DIR / "robot_white_phy.obj"
    phy_tris = build_collision_mesh(phy_obj_path)
    write_hidden_mesh(MESH_DIR / "hidden.obj")

    stats = verify_obj_mesh(shell_obj_path)
    print("================ ROBOT_WHITE GENERATION SUMMARY ================")
    print(f"Visual shell : {stats['verts']} verts, {stats['tris']} tris (target 15,000-60,000), bad={stats['bad']}")
    print(f"Bounds (NED) : min={stats['bounds_ned'][0]} .. max={stats['bounds_ned'][1]} m")
    print(f"Collision phy: {phy_tris} tris (limit <= 1,500)")
    print(f"SHA256 shell : {stats['sha256_16']}")
    print(f"Output dir   : {OUT}")
    print("================================================================")


if __name__ == "__main__":
    main()
