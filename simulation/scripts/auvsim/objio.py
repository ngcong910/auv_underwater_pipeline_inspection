"""Triangle meshes in numpy arrays and a small Wavefront OBJ reader/writer.

Rules that come from the simulator (see ``simulation/stonefish``):

* a mesh is textured only when the file has both ``vt`` and ``vn``;
* there must be no ``mtllib``/``usemtl`` line (a missing material file aborts the program);
* the front side is counter-clockwise seen from outside, back faces are not drawn;
* a vertex is identified by position + normal + texture coordinate, so the writer uses the same
  index for all three (``f a/a/a b/b/b c/c/c``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np


@dataclass
class Mesh:
    """Indexed triangle mesh: one row per vertex in ``v`` (m), ``uv`` and ``n`` (unit vectors)."""

    v: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    uv: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    n: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    f: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.int64))

    @property
    def triangles(self) -> int:
        """Return the number of triangles."""
        return int(len(self.f))

    def face_vectors(self) -> np.ndarray:
        """Return the cross product of two edges of every triangle (length = twice the area)."""
        a, b, c = (self.v[self.f[:, k]] for k in range(3))
        return np.cross(b - a, c - a)

    def area(self) -> float:
        """Return the total surface area in square metres."""
        return float(0.5 * np.linalg.norm(self.face_vectors(), axis=1).sum())

    def translated(self, offset: Sequence[float]) -> "Mesh":
        """Return a copy moved by ``offset`` (m)."""
        return Mesh(self.v + np.asarray(offset, dtype=float), self.uv, self.n, self.f)


def merge(meshes: Iterable[Mesh]) -> Mesh:
    """Join meshes into one (vertices are not welded)."""
    parts = [m for m in meshes if len(m.f)]
    if not parts:
        return Mesh()
    offsets = np.cumsum([0] + [len(m.v) for m in parts[:-1]])
    return Mesh(
        np.vstack([m.v for m in parts]),
        np.vstack([m.uv for m in parts]),
        np.vstack([m.n for m in parts]),
        np.vstack([m.f + o for m, o in zip(parts, offsets)]),
    )


def grid_faces(rows: int, cols: int) -> np.ndarray:
    """Return the triangles of a rows x cols vertex grid (index = row * cols + col)."""
    r, c = np.meshgrid(np.arange(rows - 1), np.arange(cols - 1), indexing="ij")
    a = (r * cols + c).ravel()
    b, d = a + cols, a + 1
    e = b + 1
    return np.stack([np.stack([a, d, e], 1), np.stack([a, e, b], 1)], 1).reshape(-1, 3)


def orient(mesh: Mesh) -> Mesh:
    """Flip every triangle whose geometric normal points against its vertex normals."""
    if not len(mesh.f):
        return mesh
    reference = mesh.n[mesh.f].sum(axis=1)
    wrong = np.einsum("ij,ij->i", mesh.face_vectors(), reference) < 0
    faces = mesh.f.copy()
    faces[wrong] = faces[wrong][:, [0, 2, 1]]
    return Mesh(mesh.v, mesh.uv, mesh.n, faces)


def smooth_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Return area-weighted vertex normals of an indexed mesh."""
    a, b, c = (v[f[:, k]] for k in range(3))
    fn = np.cross(b - a, c - a)
    out = np.zeros_like(v)
    for k in range(3):
        for axis in range(3):
            out[:, axis] += np.bincount(f[:, k], weights=fn[:, axis], minlength=len(v))
    length = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.maximum(length, 1e-15)


def compact(mesh: Mesh) -> Mesh:
    """Drop the vertices that no triangle uses."""
    used = np.unique(mesh.f)
    remap = np.full(len(mesh.v), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return Mesh(mesh.v[used], mesh.uv[used], mesh.n[used], remap[mesh.f])


def weld(v: np.ndarray, f: np.ndarray, decimals: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Merge vertices that are equal after rounding; returns (vertices, faces)."""
    keys = np.round(v, decimals) + 0.0
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    return unique, inverse.reshape(-1)[f]


def open_edges(f: np.ndarray) -> np.ndarray:
    """Return the edges that do not belong to exactly two triangles of opposite direction."""
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = e[e[:, 0] != e[:, 1]]
    base = int(f.max()) + 1 if len(f) else 1
    forward = e[:, 0] * base + e[:, 1]
    backward = e[:, 1] * base + e[:, 0]
    keys, counts = np.unique(forward, return_counts=True)
    lookup = dict(zip(keys.tolist(), counts.tolist()))
    bad = [i for i, (a, b) in enumerate(zip(forward.tolist(), backward.tolist()))
           if lookup.get(a, 0) != 1 or lookup.get(b, 0) != 1]
    return e[bad]


def outward_fraction(mesh: Mesh) -> float:
    """Return the share of triangles whose winding agrees with the vertex normals."""
    if not len(mesh.f):
        return 1.0
    reference = mesh.n[mesh.f].sum(axis=1)
    return float((np.einsum("ij,ij->i", mesh.face_vectors(), reference) > 0).mean())


def delaunay(points: np.ndarray) -> np.ndarray:
    """Return the Delaunay triangles (indices, counter-clockwise in x-y) of plan points."""
    centre = 0.5 * (points.min(0) + points.max(0))
    local = (points - centre).astype(np.float32)
    span = int(np.abs(local).max() * 1.05) + 2  # integers: OpenCV 4 accepts no other rectangle
    division = cv2.Subdiv2D((-span, -span, 2 * span, 2 * span))
    index = {p.tobytes(): i for i, p in enumerate(local)}
    if len(index) != len(points):
        raise ValueError("duplicate points in the triangulation")
    order = np.lexsort((local[:, 1], np.floor(local[:, 0] / max(span / 60, 1.0))))
    division.insert([tuple(p) for p in local[order].tolist()])
    corners = division.getTriangleList().reshape(-1, 3, 2).astype(np.float32)
    corners = corners[(np.abs(corners) <= span).all(axis=(1, 2))]
    found = np.array([index.get(c.tobytes(), -1) for c in corners.reshape(-1, 2)],
                     dtype=np.int64).reshape(-1, 3)
    found = found[(found >= 0).all(1)]
    a, b, c = (points[found[:, k]] for k in range(3))
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    found = found[np.abs(area) > 1e-9]
    area = area[np.abs(area) > 1e-9]
    found[area < 0] = found[area < 0][:, [0, 2, 1]]
    return found


def _block(prefix: str, values: np.ndarray, decimals: int) -> str:
    """Format one numeric OBJ block."""
    values = np.round(np.asarray(values, dtype=float), decimals) + 0.0  # +0.0 removes "-0"
    line = prefix + (" %%.%df" % decimals) * values.shape[1] + "\n"
    return (line * len(values)) % tuple(values.ravel().tolist())


def write_obj(path: Path | str, mesh: Mesh, comment: str = "", decimals: int = 7,
              uv_decimals: int = 6) -> None:
    """Write ``mesh`` with LF line ends; raises ValueError for empty or non-finite data."""
    if not len(mesh.f):
        raise ValueError(f"refusing to write an empty mesh: {path}")
    if not (np.isfinite(mesh.v).all() and np.isfinite(mesh.uv).all() and np.isfinite(mesh.n).all()):
        raise ValueError(f"mesh with non-finite numbers: {path}")
    faces = np.repeat(mesh.f + 1, 3, axis=1).ravel().tolist()
    text = "".join([
        f"# {comment}\n" if comment else "",
        _block("v", mesh.v, decimals),
        _block("vt", mesh.uv, uv_decimals),
        _block("vn", mesh.n, 5),
        ("f %d/%d/%d %d/%d/%d %d/%d/%d\n" * len(mesh.f)) % tuple(faces),
    ])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("ascii"))


def read_obj(path: Path | str) -> Mesh:
    """Read a triangulated OBJ whose faces use equal position/texture/normal indices."""
    lines: dict[str, list[str]] = {"v": [], "vt": [], "vn": [], "f": []}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        head, _, rest = line.partition(" ")
        if head in lines:
            lines[head].append(rest)
        elif head in ("mtllib", "usemtl"):
            raise ValueError(f"material statement in {path}")
    numbers = {k: np.array(" ".join(lines[k]).split(), dtype=float).reshape(-1, n)
               for k, n in (("v", 3), ("vt", 2), ("vn", 3))}
    corners = " ".join(lines["f"]).split()
    index = np.array([c.split("/") for c in corners], dtype=np.int64)
    if len(corners) != 3 * len(lines["f"]) or (index != index[:, :1]).any():
        raise ValueError(f"{path}: only triangles with equal v/vt/vn indices are supported")
    return Mesh(numbers["v"], numbers["vt"], numbers["vn"], index[:, 0].reshape(-1, 3) - 1)
