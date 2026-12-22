"""
Build a work-class style ROV shell (central hull, two banded floats, two manipulator arms with grippers)
in Blender and export it for Stonefish as one OBJ + one small palette texture.

It is a VISUAL shell for the existing MOLA AUV: physics meshes, thrusters, sensors and lights of the
robot are untouched (see scenarios/mola_auv_network_rov.scn). The arms are static geometry.

Run headless (no Blender window):
  blender -b --python tools/gen_rov_blender.py
Outputs (under mola_auv_sim/data/rov_arms/):
  mesh/rov_shell.obj      robot frame: X forward, Y right, Z down, metres
  texture/rov_palette.png 8 flat colours, the OBJ's UVs point at the cell centres
  rov_shell.blend         editable source (Blender frame: X forward, Y left, Z up)
  preview.png             quick render
"""
import math
import pathlib

import bmesh
import bpy
from mathutils import Matrix, Vector

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "simulation/mbari_vehicles_sim/stonefish_ws/src/MOLA_AUV/mola_auv_sim/data/rov_arms"

PALETTE = {                     # linear-ish sRGB values, 0..1
    "navy":   (0.04, 0.08, 0.20),
    "yellow": (1.00, 0.62, 0.04),
    "steel":  (0.13, 0.15, 0.19),
    "light":  (0.55, 0.63, 0.74),
    "glow":   (0.55, 0.92, 1.00),
    "black":  (0.02, 0.02, 0.03),
    "orange": (0.95, 0.38, 0.03),
    "glass":  (0.10, 0.30, 0.42),
}
NAMES = list(PALETTE)


def uv_of(color):
    return ((NAMES.index(color) + 0.5) / len(NAMES), 0.5)


class Builder:
    def __init__(self):
        self.bm = bmesh.new()
        self.uv = self.bm.loops.layers.uv.new("UVMap")

    def _paint(self, geom, color):
        u = uv_of(color)
        faces = {f for v in geom for f in v.link_faces}
        for f in faces:
            for loop in f.loops:
                loop[self.uv].uv = u

    def cyl(self, p0, p1, r0, color, r1=None, seg=28):
        p0, p1 = Vector(p0), Vector(p1)
        axis = p1 - p0
        rot = Vector((0, 0, 1)).rotation_difference(axis.normalized()).to_matrix().to_4x4()
        mat = Matrix.Translation((p0 + p1) / 2) @ rot
        res = bmesh.ops.create_cone(self.bm, cap_ends=True, cap_tris=False, segments=seg,
                                    radius1=r0, radius2=r0 if r1 is None else r1, depth=axis.length, matrix=mat)
        self._paint(res["verts"], color)

    def ball(self, c, r, color):
        res = bmesh.ops.create_uvsphere(self.bm, u_segments=16, v_segments=10, radius=r, matrix=Matrix.Translation(c))
        self._paint(res["verts"], color)

    def box(self, c, size, color, rot_z=0.0, rot_y=0.0):
        mat = (Matrix.Translation(c) @ Matrix.Rotation(rot_z, 4, "Z") @ Matrix.Rotation(rot_y, 4, "Y")
               @ Matrix.Diagonal((size[0], size[1], size[2], 1.0)))
        res = bmesh.ops.create_cube(self.bm, size=1.0, matrix=mat)
        self._paint(res["verts"], color)


def build(b: Builder):
    # --- central hull (camera of the real robot sits at x = 0.45, so nothing goes past x = 0.435)
    b.cyl((-0.34, 0, 0), (0.30, 0, 0), 0.105, "navy")
    b.cyl((-0.385, 0, 0), (-0.34, 0, 0), 0.07, "steel", r1=0.105)
    b.cyl((-0.24, 0, 0), (-0.18, 0, 0), 0.109, "steel")
    b.cyl((0.06, 0, 0), (0.10, 0, 0), 0.109, "steel")
    b.cyl((0.30, 0, 0), (0.395, 0, 0), 0.118, "steel")
    b.cyl((0.395, 0, 0), (0.42, 0, 0), 0.118, "light", r1=0.095)
    b.cyl((0.42, 0, 0), (0.432, 0, 0), 0.078, "glass")
    b.cyl((0.432, 0, 0), (0.435, 0, 0), 0.03, "glow")

    for s in (1, -1):                                   # s = +1 left (Blender +Y), -1 right
        y = 0.20 * s
        # --- banded float on top
        zf, rf = 0.21, 0.055
        bands = [(-0.40, -0.27, "yellow"), (-0.27, -0.21, "navy"), (-0.21, -0.02, "yellow"),
                 (-0.02, 0.04, "navy"), (0.04, 0.19, "yellow")]
        for x0, x1, col in bands:
            b.cyl((x0, y, zf), (x1, y, zf), rf, col)
        b.cyl((0.19, y, zf), (0.25, y, zf), rf, "navy", r1=0.03)
        b.cyl((-0.43, y, zf), (-0.40, y, zf), 0.035, "steel", r1=rf)
        for x in (-0.30, 0.10):                         # struts float -> hull
            b.box((x, 0.115 * s, 0.135), (0.05, 0.16, 0.035), "steel", rot_y=0.0)
            b.box((x, 0.175 * s, 0.165), (0.05, 0.035, 0.07), "steel")

        # --- manipulator arm (static): shoulder -> elbow -> wrist -> two-finger gripper
        sh = Vector((0.20, 0.275 * s, -0.115))
        el = Vector((0.37, 0.335 * s, -0.235))
        wr = Vector((0.52, 0.315 * s, -0.275))
        b.box((0.20, 0.19 * s, -0.10), (0.07, 0.17, 0.045), "steel")       # mount to hull
        b.cyl(sh - Vector((0.05, 0, 0)), sh + Vector((0.05, 0, 0)), 0.042, "navy")
        b.cyl(sh + Vector((0.05, 0, 0)), sh + Vector((0.056, 0, 0)), 0.026, "glow")
        b.ball(sh, 0.036, "steel")
        b.cyl(sh, el, 0.021, "yellow")
        b.cyl(sh.lerp(el, 0.35), sh.lerp(el, 0.65), 0.026, "black")
        b.ball(el, 0.031, "steel")
        b.cyl(el, wr, 0.017, "light")
        b.cyl(el.lerp(wr, 0.25), el.lerp(wr, 0.55), 0.022, "orange")
        b.ball(wr, 0.026, "steel")
        palm = wr + Vector((0.035, 0, -0.008))
        b.box(palm, (0.05, 0.05, 0.03), "navy")
        for side in (1, -1):                            # fingers open sideways
            k0 = palm + Vector((0.025, 0.02 * side, 0))
            k1 = k0 + Vector((0.05, 0.028 * side, -0.004))
            k2 = k1 + Vector((0.05, -0.022 * side, -0.006))
            b.cyl(k0, k1, 0.009, "steel", seg=10)
            b.cyl(k1, k2, 0.007, "yellow", r1=0.004, seg=10)
            b.ball(k1, 0.011, "black")


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    (OUT / "mesh").mkdir(parents=True, exist_ok=True)
    (OUT / "texture").mkdir(parents=True, exist_ok=True)

    b = Builder()
    build(b)
    bmesh.ops.triangulate(b.bm, faces=b.bm.faces[:])
    me = bpy.data.meshes.new("rov_shell")
    b.bm.to_mesh(me)
    b.bm.free()
    for p in me.polygons:
        p.use_smooth = True
    me.set_sharp_from_angle(angle=math.radians(40))
    ob = bpy.data.objects.new("rov_shell", me)
    bpy.context.scene.collection.objects.link(ob)

    # palette texture + material (so the .blend looks right when opened)
    cell = 16
    img = bpy.data.images.new("rov_palette", width=cell * len(NAMES), height=cell, alpha=False)
    px = []
    for _ in range(cell):
        for n in NAMES:
            px += list(PALETTE[n]) * 0 + [c for _ in range(cell) for c in (*PALETTE[n], 1.0)]
    img.pixels = px
    img.filepath_raw = str(OUT / "texture" / "rov_palette.png")
    img.file_format = "PNG"
    img.save()
    mat = bpy.data.materials.new("rov_palette")
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.interpolation = "Closest"
    mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    me.materials.append(mat)

    # light + camera for the preview and for whoever opens the file
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.rotation_euler = (math.radians(50), 0, math.radians(120))
    sun.data.energy = 4.0
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    cam.location = (1.25, -1.05, 0.55)
    cam.rotation_euler = (Vector((0.05, 0, -0.03)) - Vector(cam.location)).to_track_quat("-Z", "Y").to_euler()
    for o in (sun, cam):
        bpy.context.scene.collection.objects.link(o)
    sc = bpy.context.scene
    sc.camera = cam
    world = bpy.data.worlds.new("World")
    world.color = (0.02, 0.12, 0.16)
    sc.world = world
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "rov_shell.blend"))

    # export in the robot frame: (x, y, z)_blender -> (x, -y, -z) = rotate 180 deg about X
    ex = ob.copy()
    ex.data = me.copy()
    bpy.context.scene.collection.objects.link(ex)
    ex.data.transform(Matrix.Rotation(math.pi, 4, "X"))
    bpy.ops.object.select_all(action="DESELECT")
    ex.select_set(True)
    bpy.context.view_layer.objects.active = ex
    bpy.ops.wm.obj_export(filepath=str(OUT / "mesh" / "rov_shell.obj"), export_selected_objects=True,
                          forward_axis="Y", up_axis="Z", export_materials=False, export_uv=True,
                          export_normals=True, export_triangulated_mesh=True)
    bpy.data.objects.remove(ex)

    try:
        sc.render.engine = "BLENDER_WORKBENCH"
        sc.display.shading.light = "STUDIO"
        sc.display.shading.color_type = "TEXTURE"
        sc.render.resolution_x, sc.render.resolution_y = 960, 600
        sc.render.filepath = str(OUT / "preview.png")
        bpy.ops.render.render(write_still=True)
    except Exception as e:  # preview is optional
        print("[ROV] preview render skipped:", e)

    v = [ob.matrix_world @ vv.co for vv in me.vertices]
    lo = Vector((min(p.x for p in v), min(p.y for p in v), min(p.z for p in v)))
    hi = Vector((max(p.x for p in v), max(p.y for p in v), max(p.z for p in v)))
    print(f"[ROV] {len(me.vertices)} verts, {len(me.polygons)} tris, bounds {tuple(round(c, 3) for c in lo)} .. "
          f"{tuple(round(c, 3) for c in hi)} -> {OUT}")


if __name__ == "__main__":
    main()
