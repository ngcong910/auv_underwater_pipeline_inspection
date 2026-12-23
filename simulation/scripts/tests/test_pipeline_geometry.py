"""Tests of the route, the sections and the seabed (no files, no textures)."""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auvsim import centerline, objio, pipeline, seabed  # noqa: E402


class Route(unittest.TestCase):
    """The 1 km route satisfies the owner's specification for many seeds."""

    def test_long_route(self):
        preset = pipeline.load_preset("pipeline_1000m")
        for seed in (preset["seed"], 1, 2, 3, 4, 5):
            preset["seed"] = seed
            elements = pipeline._route(preset)
            path = centerline.PlanPath(elements)
            kinds = [e.kind for e in elements]
            angles = [abs(math.degrees(e.angle)) for e in elements if e.kind == "elbow"]
            with self.subTest(seed=seed):
                self.assertEqual(kinds, ["straight", "elbow"] * (len(kinds) // 2) + ["straight"])
                self.assertGreaterEqual(kinds.count("straight"), 20)
                self.assertGreaterEqual(len(angles), 19)
                self.assertTrue(all(9.99 <= a <= 60.01 for a in angles), angles)
                self.assertLess(abs(path.length - 1000.0), 10.0)
                s = np.arange(0.0, path.length, 0.5)
                x, y, _ = path.evaluate(s)
                xy = np.stack([x, y], 1)
                self.assertGreaterEqual(centerline.self_distance(xy, s, 45.0), 15.0)

    def test_arc_geometry(self):
        path = centerline.PlanPath([centerline.Element("straight", 3.0),
                                    centerline.elbow(90.0, 2.5),
                                    centerline.Element("straight", 2.0)])
        x, y, psi = path.evaluate(np.array([3.0, path.length - 2.0, path.length, -1.0]))
        np.testing.assert_allclose(x, [3.0, 5.5, 5.5, -1.0], atol=1e-12)
        np.testing.assert_allclose(y, [0.0, 2.5, 4.5, 0.0], atol=1e-12)
        np.testing.assert_allclose(psi[:3], [0.0, math.pi / 2, math.pi / 2], atol=1e-12)


class Frames(unittest.TestCase):
    """Surface coordinates follow the platform contract."""

    @classmethod
    def setUpClass(cls):
        cls.layout = pipeline.build_geometry(pipeline.load_preset("development"))

    def test_axes(self):
        _, t, u, n = self.layout.surface.frame(np.linspace(0.1, 29.9, 60))
        self.assertTrue((u[:, 2] < -0.99).all(), "theta = 0 is the top, z points down")
        np.testing.assert_allclose((t * u).sum(1), 0.0, atol=2e-3)
        np.testing.assert_allclose(np.cross(t, u), n, atol=2e-3)
        # +90 deg is on the right side when looking along +s
        right = np.stack([-t[:, 1], t[:, 0], 0 * t[:, 0]], 1)
        self.assertTrue(((n * right).sum(1) > 0.98).all())

    def test_length_slope_and_radius(self):
        self.assertAlmostEqual(self.layout.surface.length, 30.0, delta=0.3)
        slope, radius = self.layout.axis.slope_and_radius()
        self.assertLessEqual(math.degrees(slope), 6.0)
        self.assertGreaterEqual(radius, 40.0)

    def test_section_rings(self):
        limit = self.layout.preset["pipe"]["max_ring_step_deg"]
        for a, b in zip(self.layout.sections[:-1], self.layout.sections[1:]):
            self.assertEqual(a.s1, b.s0)
        for section in self.layout.sections:
            _, t, _, _ = self.layout.surface.frame(section.stations)
            turn = np.degrees(np.arccos(np.clip((t[:-1] * t[1:]).sum(1), -1, 1)))
            self.assertLessEqual(turn.max(), limit + 1e-3, section.name)

    def test_mesh_is_close_to_the_exact_pipe(self):
        """The mesh axis may differ from the smooth centreline by at most 2 cm; report the error."""
        s = np.linspace(0.0, self.layout.surface.length, 4000)
        smooth, polyline = self.layout.axis.frame(s)[0], self.layout.surface.frame(s)[0]
        error = np.linalg.norm(smooth - polyline, axis=1).max()
        self.assertLess(error, 0.02)
        self.assertLess(error, 0.0015)  # what the presets aim at

    def test_steep_profile_is_flattened(self):
        path = centerline.PlanPath([centerline.Element("straight", 60.0)])
        axis = centerline.Axis(path, lambda x, y: 10.0 + 1.5 * np.sin(0.35 * x))
        slope, radius = axis.slope_and_radius()
        self.assertLess(axis.flattening, 1.0)
        self.assertLessEqual(math.degrees(slope), 6.0)
        self.assertGreaterEqual(radius, 40.0)


class Ground(unittest.TestCase):
    """The seabed is one closed height field and buries the pipe as requested."""

    @classmethod
    def setUpClass(cls):
        cls.layout = pipeline.build_geometry(pipeline.load_preset("development"))

    def test_height_field_is_watertight(self):
        mesh = self.layout.sand
        normals = np.cross(mesh.v[mesh.f[:, 1]] - mesh.v[mesh.f[:, 0]],
                           mesh.v[mesh.f[:, 2]] - mesh.v[mesh.f[:, 0]])
        self.assertTrue((normals[:, 2] < 0).all(), "all triangles face up (NED: -z)")
        edges = objio.open_edges(mesh.f)
        far = np.abs(mesh.d[edges.ravel()]).min() if len(edges) else np.inf
        self.assertGreater(far, 100.0, "only the outer border of the skirt may be open")
        # plan area of all triangles = area of the outline: no overlap and no gap
        loop = {int(a): int(b) for a, b in edges}
        order = [next(iter(loop))]
        while loop[order[-1]] != order[0]:
            order.append(loop[order[-1]])
        x, y = mesh.v[order, 0], mesh.v[order, 1]
        outline = 0.5 * abs(float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()))
        self.assertAlmostEqual(0.5 * np.abs(normals[:, 2]).sum() / outline, 1.0, places=6)

    def test_tiles_share_their_border_vertices(self):
        settings = pipeline._terrain_settings(self.layout.preset)
        tiles = seabed.cut_tiles(self.layout.sand, settings, self.layout.surface.length, 2.4)
        self.assertGreaterEqual(len(tiles), 3)
        self.assertEqual(sum(m.triangles for _, m in tiles), len(self.layout.sand.f))
        known = {tuple(p) for p in self.layout.sand.v.tolist()}
        for name, mesh in tiles:
            self.assertTrue({tuple(p) for p in mesh.v.tolist()} <= known, name)

    def test_burial(self):
        stats = self.layout.burial.statistics()
        self.assertAlmostEqual(stats["mean"], 0.25, delta=0.03)
        self.assertGreaterEqual(stats["min"], 0.13)
        self.assertLessEqual(stats["max"], 0.37)

    def test_burial_measurement_on_a_known_plane(self):
        """A flat bed at R cos(pi f) below the axis buries exactly the fraction f."""
        path = centerline.PlanPath([centerline.Element("straight", 10.0)])
        axis = centerline.Axis(path, lambda x, y: np.full_like(np.asarray(x, float), 5.0))
        sections, _ = centerline.split_sections(axis, 5.0, 12.0, 3.0, 0.001)
        surface = centerline.PipeSurface(axis, sections, 0.25)
        for fraction in (0.10, 0.25, 0.40):
            z = 5.0 + 0.25 * math.cos(math.pi * fraction)
            corner = np.array([[-5, -5, z], [15, -5, z], [15, 5, z], [-5, 5, z]], dtype=float)
            triangles = corner[[[0, 1, 2], [0, 2, 3]]]
            measured = seabed.measure_burial(triangles, surface, np.linspace(1.0, 9.0, 7))
            np.testing.assert_allclose(measured.fraction, fraction, atol=0.002)
            np.testing.assert_allclose(measured.right_deg, 180.0 * (1 - fraction), atol=0.3)


class ObjFiles(unittest.TestCase):
    """OBJ writer rules of the simulator."""

    def test_round_trip(self):
        import tempfile
        mesh = objio.orient(objio.Mesh(
            np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, -1e-9]], dtype=float),
            np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float),
            np.tile([0.0, 0.0, 1.0], (4, 1)), np.array([[0, 2, 1], [1, 3, 2]])))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "m.obj"
            objio.write_obj(path, mesh)
            text = path.read_bytes()
            self.assertNotIn(b"\r", text)
            self.assertNotIn(b"mtllib", text)
            self.assertNotIn(b"-0.0000000", text)
            back = objio.read_obj(path)
        np.testing.assert_allclose(back.v, mesh.v, atol=1e-7)
        np.testing.assert_array_equal(back.f, mesh.f)
        self.assertEqual(objio.outward_fraction(back), 1.0)

    def test_empty_and_broken_meshes_are_refused(self):
        with self.assertRaises(ValueError):
            objio.write_obj("never.obj", objio.Mesh())
        bad = objio.Mesh(np.array([[0, 0, np.nan]] * 3), np.zeros((3, 2)), np.zeros((3, 3)),
                         np.array([[0, 1, 2]]))
        with self.assertRaises(ValueError):
            objio.write_obj("never.obj", bad)


if __name__ == "__main__":
    unittest.main()
