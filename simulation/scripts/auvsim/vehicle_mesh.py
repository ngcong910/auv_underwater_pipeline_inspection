"""Meshes of the vehicle, built from the drawn shell and the numbers in vehicle.yaml.

The drawn shell is one OBJ file made of many closed pieces.  They are told apart by their
connectivity, their position and the texture cell they use, so no Blender is needed and the
result is the same on every machine.
"""

import math

import numpy as np

from . import geometry
from .geometry import Mesh

# Cells of the drawn 4 x 2 colour atlas: name -> (column, row), row 0 at the bottom.
ATLAS = {
    "white_top": (0, 0), "white_side": (1, 0), "white_recess": (2, 0), "seam_gray": (3, 0),
    "dark_motor": (0, 1), "prop_gray": (1, 1), "cam_glass": (2, 1), "led_glow": (3, 1),
}
MAX_HULL_FACES = 400


# --------------------------------------------------------------------------- drawn shell
class DrawnShell:
    """The drawn shell split into its pieces."""

    def __init__(self, path):
        self.mesh = geometry.read_obj(path)
        self.pieces = []
        for faces in geometry.connected_components(self.mesh):
            piece = geometry.submesh(self.mesh, faces)
            centre_uv = piece.uvs.reshape(-1, 2).mean(0)
            cell = (int(centre_uv[0] * 4.0), int(centre_uv[1] * 2.0))
            self.pieces.append((faces, piece, cell))

    def _is_blade(self, cell):
        return cell == ATLAS["prop_gray"]

    def body(self):
        """Everything except the propeller blades."""
        faces = np.concatenate([f for f, _, cell in self.pieces if not self._is_blade(cell)])
        return geometry.submesh(self.mesh, np.sort(faces), "body")

    def fairing(self):
        """The closed main hull: the piece with the largest volume."""
        return max((p for _, p, _ in self.pieces),
                   key=lambda p: abs(geometry.solid_properties(p)[0]))

    def centre_line_pieces(self):
        """Fairing, camera housing at the nose, bulkhead and tether connector at the tail."""
        out = [self.fairing()]
        for _, piece, _ in self.pieces:
            low, high = piece.vertices.min(0), piece.vertices.max(0)
            if abs(low[1] + high[1]) < 1e-3 and (low[0] > 0.25 or high[0] < -0.25):
                out.append(piece)
        return out

    def propeller(self, position, axis):
        """Blades of the thruster at `position`, moved to the origin with `axis` along +X."""
        blades = [p for _, p, cell in self.pieces if self._is_blade(cell)
                  and np.linalg.norm(p.vertices.mean(0) - position) < 0.05]
        if len(blades) != 3:
            raise ValueError(f"expected 3 blades at {position}, found {len(blades)}")
        merged = geometry.merge_meshes(blades, "propeller")
        centre = np.mean([geometry.solid_properties(b)[1] for b in blades], axis=0)
        rotation = geometry.rpy_to_matrix(*geometry.rpy_for_x_axis(axis)).T
        return merged.transformed(rotation, -rotation @ centre)


def propeller_is_right_handed(mesh):
    """True if a propeller with its axis along +X advances along +X when it turns about +X."""
    slope = 0.0
    for faces in geometry.connected_components(mesh):
        blade = geometry.submesh(mesh, faces).vertices
        radial = geometry.unit(blade.mean(0) * [0.0, 1.0, 1.0])
        tangent = np.cross([1.0, 0.0, 0.0], radial)
        along, around = blade[:, 0] - blade[:, 0].mean(), blade @ tangent
        slope += float((along * (around - around.mean())).sum())
    return slope > 0.0


def hull_physics(shell):
    """Closed convex hull of the fairing with nose and tail, at most MAX_HULL_FACES triangles."""
    points = np.concatenate([piece.vertices for piece in shell.centre_line_pieces()])
    k = np.arange(1200) + 0.5                # extreme points along 1200 evenly spread directions
    polar, azimuth = np.arccos(1.0 - k / 600.0), math.pi * (1.0 + math.sqrt(5.0)) * k
    directions = np.stack([np.cos(polar), np.sin(polar) * np.cos(azimuth),
                           np.sin(polar) * np.sin(azimuth)])
    points = np.round(points[np.unique(np.argmax(points @ directions, axis=0))], 5)
    hull = geometry.convex_hull(np.concatenate([points, points * [1.0, -1.0, 1.0]]),
                                MAX_HULL_FACES)
    hull.name = "hull_physics"
    return hull


# --------------------------------------------------------------------------- added parts
def paint(mesh, cell, crease_deg=40.0):
    """Give a mesh texture coordinates inside one atlas cell (lighter towards the top)."""
    column, row = ATLAS[cell]
    corners = mesh.triangles()
    height = -corners[..., 2]
    low, high = height.min(), height.max()
    v = (height - low) / max(high - low, 1e-6)
    uv = np.stack([np.full_like(v, (column + 0.5) / 4.0), (row + 0.08 + 0.84 * v) / 2.0], axis=-1)
    return Mesh(mesh.vertices, mesh.faces, uv, geometry.crease_normals(mesh, crease_deg))


def paint_disc(mesh, cell, centre, axis, radius):
    """Texture coordinates for a round lens: the middle of the cell at the centre of the disc."""
    column, row = ATLAS[cell]
    side = geometry.unit(np.cross(axis, [0.0, 0.0, 1.0]))
    up = np.cross(side, axis)
    relative = (mesh.triangles() - centre) / radius
    u, v = 0.5 + 0.42 * relative @ side, 0.5 + 0.42 * relative @ up
    uv = np.stack([(column + u) / 4.0, (row + v) / 2.0], axis=-1)
    return Mesh(mesh.vertices, mesh.faces, uv, geometry.crease_normals(mesh))


def placed_cylinder(centre, axis, radius, length, front_radius=None, segments=28):
    """Cylinder or cone frustum with its middle at `centre` and its front towards `axis`."""
    mesh = geometry.cylinder_mesh(radius, length, segments, front_radius)
    return mesh.transformed(geometry.rpy_to_matrix(*geometry.rpy_for_x_axis(axis)), centre)


def tube(path, radius, segments=14):
    """Closed round tube along a polyline; the frame is carried along without twist."""
    path = np.asarray(path, dtype=float)
    tangents = [geometry.unit(path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)])
                for i in range(len(path))]
    start = [0.0, 0.0, 1.0] if abs(tangents[0][2]) < 0.9 else [1.0, 0.0, 0.0]
    side = geometry.unit(np.cross(tangents[0], start))
    angle = 2.0 * math.pi * np.arange(segments) / segments
    rings = []
    for point, tangent in zip(path, tangents):
        side = geometry.unit(side - (side @ tangent) * tangent)
        up = np.cross(tangent, side)
        rings.append(point + radius * (np.outer(np.cos(angle), side)
                                       + np.outer(np.sin(angle), up)))
    vertices = np.concatenate(rings + [path[[0, -1]]])
    faces, last = [], (len(path) - 1) * segments
    for i in range(segments):
        j = (i + 1) % segments
        for k in range(0, last, segments):
            n = k + segments
            faces += [(k + i, k + j, n + j), (k + i, n + j, n + i)]
        faces += [(len(vertices) - 2, j, i), (len(vertices) - 1, last + i, last + j)]
    return Mesh(vertices, np.array(faces))


def smooth_path(corners, bend, steps=5):
    """Polyline with every inner corner replaced by a rounded bend of length `bend`."""
    points = [np.asarray(corners[0], dtype=float)]
    for before, corner, after in zip(corners, corners[1:], corners[2:]):
        corner = np.asarray(corner, dtype=float)
        a = corner + bend * geometry.unit(np.asarray(before) - corner)
        b = corner + bend * geometry.unit(np.asarray(after) - corner)
        for t in np.linspace(0.0, 1.0, steps):
            points.append((1 - t) ** 2 * a + 2 * t * (1 - t) * corner + t ** 2 * b)
    points.append(np.asarray(corners[-1], dtype=float))
    return np.array(points)


def rounded_box(size, bevel):
    """Box with bevelled edges and corners, centred at the origin (convex hull of 24 points)."""
    half = np.asarray(size, dtype=float) / 2.0
    points = []
    for signs in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T:
        for axis in range(3):
            inner = half - bevel
            inner[axis] = half[axis]
            points.append(signs * inner)
    return geometry.convex_hull(points)


def boom_path(position, axis, housing_length):
    """Centre line of a lamp boom: shoulder of the hull, over the front duct, to the lamp."""
    side = math.copysign(1.0, position[1])
    back = position + (0.05 - 0.6 * housing_length) * axis
    return smooth_path([(0.105, side * 0.070, -0.055), (0.135, side * 0.110, -0.078),
                        (0.200, side * 0.290, -0.078), back], 0.025)


def lamp_with_boom(vehicle, side):
    """Lamp housing, glowing lens and boom of one side."""
    data = vehicle.data["lamps"]
    position, axis = vehicle.lamp_mounts("boom")[side]
    radius, length = data["housing_radius_m"], data["housing_length_m"]
    front = position + 0.05 * axis          # Stonefish draws the light disc here
    lens = data["radius_m"]
    path = boom_path(position, axis, length)
    parts = [
        paint(placed_cylinder(front - 0.36 * length * axis, axis, radius, 0.70 * length),
              "dark_motor"),
        paint(placed_cylinder(front - 0.86 * length * axis, axis, 0.55 * radius, 0.30 * length,
                              radius), "dark_motor"),
        paint_disc(placed_cylinder(front - 0.004 * axis, axis, lens, 0.007), "led_glow",
                   front, axis, lens),
        paint(tube(path, data["boom_radius_m"]), "seam_gray", 50.0),
        paint(placed_cylinder(path[0] + 0.4 * (path[1] - path[0]),
                              geometry.unit(path[1] - path[0]), 0.016, 0.024), "dark_motor"),
    ]
    return geometry.merge_meshes(parts)


def dvl_puck(vehicle):
    """Round DVL housing under the hull with four transducer discs."""
    position = np.array(vehicle.data["sensors"]["dvl"]["position_m"], dtype=float)
    down = np.array([0.0, 0.0, 1.0])
    parts = [paint(placed_cylinder(position - 0.016 * down, down, 0.038, 0.030), "dark_motor")]
    for angle in np.radians((45.0, 135.0, 225.0, 315.0)):
        offset = 0.019 * np.array([math.cos(angle), math.sin(angle), 0.0])
        parts.append(paint(placed_cylinder(position + offset - 0.002 * down, down, 0.011, 0.004),
                           "seam_gray"))
    return geometry.merge_meshes(parts)


def sonar_housing(vehicle):
    """Forward-looking sonar under the nose: bevelled box, window and bracket."""
    data = vehicle.data["sensors"]["fls"]
    position = np.array(data["position_m"], dtype=float)
    tilt = math.radians(data["tilt_down_deg"])
    rotation = geometry.rpy_to_matrix(0.0, -tilt, 0.0)
    axis = rotation @ [1.0, 0.0, 0.0]
    body = rounded_box((0.056, 0.100, 0.044), 0.008).transformed(
        rotation, position - 0.030 * axis)
    window = rounded_box((0.006, 0.084, 0.028), 0.002).transformed(
        rotation, position - 0.003 * axis)
    bracket = rounded_box((0.034, 0.030, 0.060), 0.004).transformed(
        None, position + [-0.042, 0.0, -0.040])
    return geometry.merge_meshes([paint(body, "dark_motor"), paint(window, "cam_glass"),
                                  paint(bracket, "seam_gray")])


def visual_mesh(vehicle, shell):
    """Drawn shell without propellers, with lamp booms, DVL and sonar added."""
    body = shell.body()
    parts = [Mesh(body.vertices, body.faces, body.uvs, geometry.crease_normals(body, 45.0))]
    parts += [lamp_with_boom(vehicle, "left"), lamp_with_boom(vehicle, "right"),
              dvl_puck(vehicle), sonar_housing(vehicle)]
    return geometry.merge_meshes(parts, "auv_visual")


def hidden_mesh():
    """One tiny triangle: display mesh of parts that must not be drawn."""
    return Mesh(np.array([[0.0, 0.0, 0.0], [1e-4, 0.0, 0.0], [0.0, 1e-4, 0.0]]),
                np.array([[0, 1, 2]]), np.full((1, 3, 2), 0.5),
                np.tile([0.0, 0.0, 1.0], (1, 3, 1)), "hidden")


def build_all(vehicle, shell):
    """{file name: mesh} of every generated mesh of the vehicle."""
    propellers = {}
    for thruster in vehicle.thrusters:
        key = "right" if thruster.right_handed else "left"
        if key not in propellers:
            propellers[key] = shell.propeller(thruster.position, thruster.direction)
    return {
        "auv_visual.obj": visual_mesh(vehicle, shell),
        "propeller_right.obj": propellers["right"],
        "propeller_left.obj": propellers["left"],
        "hull_physics.obj": hull_physics(shell),
        "duct_physics.obj": vehicle.helper_mesh("duct"),
        "lamp_physics.obj": vehicle.helper_mesh("lamp"),
        "hidden.obj": hidden_mesh(),
    }
