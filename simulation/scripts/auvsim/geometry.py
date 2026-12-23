"""Rotations, triangle meshes and solid-body properties.  Only numpy is needed.

Frames follow the project contract: world NED, body FRD, rotation body->world
R = Rz(yaw) @ Ry(pitch) @ Rx(roll), the same order as `rpy` in Stonefish scenario files.
"""

import math
from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------- rotations
def rpy_to_matrix(roll, pitch, yaw):
    """Rotation matrix Rz(yaw) @ Ry(pitch) @ Rx(roll); angles in radians."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def matrix_to_rpy(matrix):
    """Inverse of rpy_to_matrix.  At pitch = +-90 deg the roll is set to zero."""
    m = np.asarray(matrix, dtype=float)
    pitch = math.asin(max(-1.0, min(1.0, -m[2, 0])))
    if abs(m[2, 0]) < 1.0 - 1e-12:
        return math.atan2(m[2, 1], m[2, 2]), pitch, math.atan2(m[1, 0], m[0, 0])
    return 0.0, pitch, math.atan2(-m[0, 1], m[1, 1])


def rpy_for_x_axis(direction):
    """rpy of a frame whose +X axis points along `direction` (roll = 0): thruster frames."""
    d = unit(direction)
    horizontal = math.hypot(d[0], d[1])
    yaw = math.atan2(d[1], d[0]) if horizontal > 1e-9 else 0.0
    return 0.0, math.atan2(-d[2], horizontal), yaw


def rpy_for_z_axis(direction):
    """rpy of a frame whose +Z axis points along `direction` (roll = 0): spot lights."""
    d = unit(direction)
    horizontal = math.hypot(d[0], d[1])
    yaw = math.atan2(d[1], d[0]) if horizontal > 1e-9 else 0.0
    return 0.0, math.atan2(horizontal, d[2]), yaw


def optical_rpy(tilt_down):
    """rpy of a forward camera or sonar tilted `tilt_down` radians below the horizon.

    The optical frame has x right in the image, y down and z along the view axis.
    """
    return math.pi / 2 - tilt_down, 0.0, math.pi / 2


def unit(vector):
    """Vector divided by its length."""
    v = np.asarray(vector, dtype=float)
    length = float(np.linalg.norm(v))
    if length < 1e-12:
        raise ValueError("a direction must not be the zero vector")
    return v / length


def wrap_angle(angle):
    """Angle in radians wrapped to (-pi, pi]."""
    wrapped = math.fmod(angle, 2.0 * math.pi)
    if wrapped <= -math.pi:
        wrapped += 2.0 * math.pi
    elif wrapped > math.pi:
        wrapped -= 2.0 * math.pi
    return wrapped


# --------------------------------------------------------------------------- meshes
@dataclass
class Mesh:
    """Triangle mesh.  `uvs` and `normals` are per triangle corner, shape (n, 3, 2) / (n, 3, 3)."""

    vertices: np.ndarray
    faces: np.ndarray
    uvs: np.ndarray = None
    normals: np.ndarray = None
    name: str = field(default="mesh")

    def triangles(self):
        """Corner positions, shape (n, 3, 3)."""
        return self.vertices[self.faces]

    def transformed(self, rotation=None, translation=None):
        """Copy rotated by `rotation` and then moved by `translation`."""
        rot = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
        shift = np.zeros(3) if translation is None else np.asarray(translation, dtype=float)
        normals = None if self.normals is None else self.normals @ rot.T
        return Mesh(self.vertices @ rot.T + shift, self.faces.copy(),
                    None if self.uvs is None else self.uvs.copy(), normals, self.name)


def read_obj(path):
    """Read an OBJ file with positions and, when present, normals and texture coordinates.

    Polygons are split into triangle fans; groups and materials are ignored.
    """
    rows = {"v": [], "vn": [], "vt": [], "f": []}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            key, _, rest = line.strip().partition(" ")
            if key in rows:
                rows[key].append(rest)

    def table(key, width):
        words = [row.split()[:width] for row in rows[key]]
        return np.array(words, dtype=float).reshape(-1, width)

    corners = []
    for row in rows["f"]:
        tokens = row.split()
        for k in range(1, len(tokens) - 1):
            corners += (tokens[0], tokens[k], tokens[k + 1])
    slashes = corners[0].count("/") if corners else 0
    if any(c.count("/") != slashes for c in corners):
        raise ValueError(f"{path}: all faces must use the same form (v, v/vt, v//vn or v/vt/vn)")
    words = " ".join(corners).replace("//", "/0/").replace("/", " ").split()
    index = np.array(words, dtype=int).reshape(-1, 3, slashes + 1) - 1
    mesh = Mesh(table("v", 3), index[:, :, 0])
    if slashes >= 1 and rows["vt"] and index[:, :, 1].min() >= 0:
        mesh.uvs = table("vt", 2)[index[:, :, 1]]
    if slashes == 2 and rows["vn"]:
        mesh.normals = table("vn", 3)[index[:, :, 2]]
    return mesh


def write_obj(path, mesh, comment="", decimals=5):
    """Write an OBJ file: v, vn (and vt when present), no groups and no material lines.

    Equal positions, normals and texture coordinates are written once.  Normals are mandatory in
    Stonefish (a mesh without them ignores its scale); missing ones are computed per vertex.
    """
    normals = mesh.normals if mesh.normals is not None else vertex_normals(mesh)[mesh.faces]
    lines = [f"# {text}\n" for text in comment.splitlines()]

    def table(values, keyword, digits):
        flat = np.round(values.reshape(-1, values.shape[-1]), digits) + 0.0
        unique, index = np.unique(flat, axis=0, return_inverse=True)
        pattern = keyword + f" %.{digits}f" * flat.shape[1] + "\n"
        lines.extend(pattern % tuple(row) for row in unique.tolist())
        return (np.asarray(index).reshape(-1, 3) + 1).tolist()

    position = table(mesh.triangles(), "v", decimals)
    normal = table(normals, "vn", 4)
    if mesh.uvs is not None:
        texture = table(mesh.uvs, "vt", 4)
        lines.extend("f %d/%d/%d %d/%d/%d %d/%d/%d\n" % (p[0], t[0], n[0], p[1], t[1], n[1],
                                                         p[2], t[2], n[2])
                     for p, t, n in zip(position, texture, normal))
    else:
        lines.extend("f %d//%d %d//%d %d//%d\n" % (p[0], n[0], p[1], n[1], p[2], n[2])
                     for p, n in zip(position, normal))
    with open(path, "w", encoding="ascii", newline="\n") as stream:
        stream.writelines(lines)


def merge_meshes(meshes, name="mesh"):
    """One mesh from several; every input must have texture coordinates and normals or none."""
    meshes = list(meshes)
    offsets = np.cumsum([0] + [len(m.vertices) for m in meshes[:-1]])
    has_uv = [m.uvs is not None for m in meshes]
    if any(has_uv) and not all(has_uv):
        raise ValueError("cannot merge meshes with and without texture coordinates")
    normals = [m.normals if m.normals is not None else vertex_normals(m)[m.faces] for m in meshes]
    return Mesh(np.concatenate([m.vertices for m in meshes]),
                np.concatenate([m.faces + o for m, o in zip(meshes, offsets)]),
                np.concatenate([m.uvs for m in meshes]) if all(has_uv) else None,
                np.concatenate(normals), name)


def face_normals_areas(mesh):
    """Unit outward normals (for counter-clockwise winding) and areas of the triangles."""
    tri = mesh.triangles()
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(cross, axis=1)
    safe = np.where(length > 0.0, length, 1.0)
    return cross / safe[:, None], 0.5 * length


def shape_signature(mesh):
    """Numbers that describe a surface but not its triangulation, to compare two meshes.

    Area [m^2], area centroid [m], second moments of the area [m^4] and bounding box [m].
    """
    _, area = face_normals_areas(mesh)
    centres = mesh.triangles().mean(axis=1)
    centroid = area @ centres / area.sum()
    offsets = centres - centroid
    moments = (offsets * area[:, None]).T @ offsets
    return np.concatenate([[area.sum()], centroid, moments[np.triu_indices(3)],
                           mesh.vertices.min(0), mesh.vertices.max(0)])


def vertex_normals(mesh):
    """Area-weighted normal per vertex."""
    tri = mesh.triangles()
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals = np.zeros_like(mesh.vertices)
    for k in range(3):
        np.add.at(normals, mesh.faces[:, k], cross)
    length = np.linalg.norm(normals, axis=1)
    return normals / np.where(length > 0.0, length, 1.0)[:, None]


def open_edges(mesh, decimals=6):
    """Number of directed edges without a partner in the opposite direction (0 = closed mesh).

    Vertices at the same position (rounded) count as one, so split vertices do not matter.
    """
    _, welded = np.unique(np.round(mesh.vertices, decimals) + 0.0, axis=0, return_inverse=True)
    faces = np.asarray(welded).reshape(-1)[mesh.faces]
    count = {}
    for a, b, c in faces:
        for edge in ((a, b), (b, c), (c, a)):
            count[edge] = count.get(edge, 0) + 1
    return sum(1 for (a, b), n in count.items() if count.get((b, a), 0) != n)


def connected_components(mesh):
    """Lists of face indices that share vertices, ordered by their first face."""
    label = np.arange(len(mesh.vertices))
    while True:
        new = label.copy()
        np.minimum.at(new, mesh.faces.ravel(), np.repeat(label[mesh.faces].min(axis=1), 3))
        new = new[new]
        if np.array_equal(new, label):
            break
        label = new
    face_label = label[mesh.faces[:, 0]]
    order = np.argsort(face_label, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(face_label[order])) + 1)
    return sorted(groups, key=lambda g: g[0])


def submesh(mesh, face_indices, name="part"):
    """Mesh with the selected faces and only the vertices they use."""
    faces = mesh.faces[face_indices]
    used, inverse = np.unique(faces, return_inverse=True)
    return Mesh(mesh.vertices[used], np.asarray(inverse).reshape(-1, 3),
                None if mesh.uvs is None else mesh.uvs[face_indices],
                None if mesh.normals is None else mesh.normals[face_indices], name)


def convex_hull(points, max_faces=None, tolerance=1e-7):
    """Convex hull of a point set as a closed mesh with outward winding.

    Points are added in the order of their distance from the hull built so far, and a point
    closer than `tolerance` metres to a face counts as lying on it (safe for coplanar input).
    With `max_faces` the construction stops early: the result then lies inside the exact hull and
    leaves the smallest details out.  Mirror images about the plane y = 0 that belong to the
    input are added together, so a symmetric vehicle keeps a symmetric hull.
    """
    pts = np.unique(np.round(np.asarray(points, dtype=float), 9) + 0.0, axis=0)
    lookup = {tuple(p): i for i, p in enumerate(pts.tolist())}
    # start tetrahedron from points that are far apart, so that it is well conditioned
    i0 = int(np.argmin(pts[:, 0]))
    rel = pts - pts[i0]
    i1 = int(np.argmax(np.linalg.norm(rel, axis=1)))
    axis = unit(rel[i1])
    i2 = int(np.argmax(np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1)))
    normal = np.cross(rel[i1], rel[i2])
    if np.linalg.norm(normal) < 1e-12:
        raise ValueError("the points lie on one line")
    height = rel @ unit(normal)
    i3 = int(np.argmax(np.abs(height)))
    if abs(height[i3]) < tolerance:
        raise ValueError("the points lie in one plane")
    if height[i3] > 0.0:
        i1, i2 = i2, i1

    def planes_of(faces):
        a, b, c = (pts[faces[:, k]] for k in range(3))
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n, axis=1)[:, None]
        return np.column_stack([n, -np.einsum("ij,ij->i", n, a)])

    def insert(index, faces, planes):
        visible = planes[:, :3] @ pts[index] + planes[:, 3] > tolerance
        if not visible.any():
            return faces, planes
        seen = faces[visible]
        edges = {tuple(e) for e in np.concatenate([seen[:, [0, 1]], seen[:, [1, 2]],
                                                   seen[:, [2, 0]]]).tolist()}
        horizon = sorted(e for e in edges if (e[1], e[0]) not in edges)
        new = np.array([(a, b, index) for a, b in horizon])
        return (np.concatenate([faces[~visible], new]),
                np.concatenate([planes[~visible], planes_of(new)]))

    faces = np.array([(i0, i1, i2), (i0, i3, i1), (i1, i3, i2), (i2, i3, i0)])
    planes = planes_of(faces)
    candidates = np.arange(len(pts))
    pending = [i for i in (lookup.get((x, -y + 0.0, z)) for x, y, z in
                           pts[[i0, i1, i2, i3]].tolist()) if i is not None]
    while True:
        for index in pending:
            faces, planes = insert(index, faces, planes)
        if max_faces is not None and len(faces) + 4 > max_faces:
            break
        distance = (pts[candidates] @ planes[:, :3].T + planes[:, 3]).max(axis=1)
        candidates, distance = candidates[distance > tolerance], distance[distance > tolerance]
        if not len(candidates):
            break
        best = int(candidates[np.argmax(np.round(distance, 9))])
        x, y, z = pts[best].tolist()
        twin = lookup.get((x, -y + 0.0, z))
        pending = [best] if twin is None or twin == best else [best, twin]
    used, inverse = np.unique(faces, return_inverse=True)
    faces = np.asarray(inverse).reshape(-1, 3)
    first = np.argmin(faces, axis=1)     # canonical order: smallest index first, faces sorted
    faces = faces[np.arange(len(faces))[:, None], (first[:, None] + np.arange(3)) % 3]
    return Mesh(pts[used], faces[np.lexsort(faces.T[::-1])])


def cylinder_mesh(radius, length, segments=24, front_radius=None):
    """Closed cylinder (or cone frustum) along +X, centred at the origin, with cap centres."""
    r_back, r_front = radius, radius if front_radius is None else front_radius
    angle = 2.0 * math.pi * np.arange(segments) / segments
    ring = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    back = np.column_stack([np.full(segments, -length / 2), ring * r_back])
    front = np.column_stack([np.full(segments, length / 2), ring * r_front])
    vertices = np.concatenate([back, front, [[-length / 2, 0, 0], [length / 2, 0, 0]]])
    faces = []
    for i in range(segments):
        j = (i + 1) % segments
        faces += [(i, j, segments + j), (i, segments + j, segments + i),
                  (2 * segments, j, i), (2 * segments + 1, segments + i, segments + j)]
    return Mesh(vertices, np.array(faces))


def crease_normals(mesh, crease_deg=40.0):
    """Corner normals: smooth across soft edges, split at edges sharper than the angle."""
    face_n, area = face_normals_areas(mesh)
    limit = math.cos(math.radians(crease_deg)) - 1e-9
    corner = np.argsort(mesh.faces.ravel(), kind="stable")          # corners grouped by vertex
    starts = np.flatnonzero(np.diff(mesh.faces.ravel()[corner], prepend=-1))
    valence = np.diff(np.append(starts, len(corner)))
    out = np.zeros((mesh.faces.size, 3))
    for k in np.unique(valence):            # all vertices with k faces at once
        group = corner[starts[valence == k][:, None] + np.arange(k)]
        n = face_n[group // 3]
        close = np.einsum("aik,ajk->aij", n, n) >= limit
        out[group] = np.einsum("aij,aj,ajk->aik", close, area[group // 3], n)
    out /= np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None]
    return out.reshape(-1, 3, 3)


# --------------------------------------------------------------------------- solid properties
def solid_properties(mesh):
    """Volume [m^3], centroid [m] and inertia per unit density about the centroid [m^5].

    Exact for a closed mesh with outward winding (sum over signed tetrahedra).
    """
    tri = mesh.triangles()
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    six_v = np.einsum("ij,ij->i", a, np.cross(b, c))
    volume = six_v.sum() / 6.0
    centroid = ((a + b + c) / 4.0 * six_v[:, None]).sum(0) / six_v.sum()
    a, b, c = a - centroid, b - centroid, c - centroid
    six_v = np.einsum("ij,ij->i", a, np.cross(b, c))
    s = a + b + c
    second = sum(np.einsum("i,ij,ik->jk", six_v, q, q) for q in (a, b, c, s)) / 120.0
    return volume, centroid, np.trace(second) * np.eye(3) - second


def point_inertia(mass, offset):
    """Parallel-axis term of a mass at `offset` from the reference point."""
    r = np.asarray(offset, dtype=float)
    return mass * ((r @ r) * np.eye(3) - np.outer(r, r))


def solid_cylinder_inertia(mass, radius, length, axis):
    """Inertia of a solid cylinder about its centre, with its axis along the vector `axis`."""
    e = unit(axis)
    axial = 0.5 * mass * radius ** 2
    transverse = mass * (3.0 * radius ** 2 + length ** 2) / 12.0
    return transverse * np.eye(3) + (axial - transverse) * np.outer(e, e)
