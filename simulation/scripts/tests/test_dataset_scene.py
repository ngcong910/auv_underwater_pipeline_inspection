"""Scene geometry: seabed queries, pipe coordinates and the projection of defects."""

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
for folder in (SCRIPTS, SCRIPTS / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import test_dataset_fixture as fixture  # noqa: E402
from auvsim import dataset_common as common  # noqa: E402
from auvsim import dataset_labels, geometry  # noqa: E402
from auvsim.dataset_scene import HeightField, Scene, projected_faces  # noqa: E402


class HeightFieldTest(unittest.TestCase):
    """Depth queries on triangles."""

    def test_random_surface(self):
        generator = np.random.default_rng(1)
        x = np.linspace(-20, 30, 26)
        z = generator.uniform(9, 11, (26, 26))
        corner = np.stack([*np.meshgrid(x, x, indexing="ij"), z], -1)
        a, b, c, d = corner[:-1, :-1], corner[1:, :-1], corner[1:, 1:], corner[:-1, 1:]
        faces = np.concatenate([np.stack([a, b, c], 2).reshape(-1, 3, 3), np.stack([a, c, d], 2).reshape(-1, 3, 3)])
        field = HeightField(faces, planes=[14.0])
        weights = generator.dirichlet((1, 1, 1), 400)
        chosen = faces[generator.integers(0, len(faces), 400)]
        points = (weights[..., None] * chosen).sum(1)
        np.testing.assert_allclose(field.depth(points[:, 0], points[:, 1]), points[:, 2], atol=1e-9)
        self.assertEqual(float(field.depth(100.0, 0.0)), 14.0)

    def test_highest_layer_and_large_triangles(self):
        low = np.array([[[-100, -100, 12.0], [100, -100, 12.0], [0, 100, 12.0]]])
        high = np.array([[[-1, -1, 10.0], [1, -1, 10.0], [0, 1, 10.0]]])
        field = HeightField(np.concatenate([low, high]))
        self.assertEqual(float(field.depth(0.0, 0.0)), 10.0)
        self.assertEqual(float(field.depth(5.0, 0.0)), 12.0)
        self.assertEqual(float(field.depth(500.0, 0.0)), math.inf)


class SceneTest(unittest.TestCase):
    """Reading the generated files and working in pipe coordinates."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.scene = Scene(fixture.make_scene(Path(cls.folder.name) / "scene"))
        cls.camera = common.Camera(1200, 800, 90.0, (0.3, 0.0, 0.0), geometry.optical_rpy(0.61), 0.05, 200.0)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_surface_and_locate_are_inverse(self):
        s = np.array([0.4, 5.55, 12.01, 23.7])
        theta = np.radians([0.0, 95.0, -120.0, 40.0])
        points, normals = self.scene.surface(s, theta)
        exact, exact_normals = fixture.surface(s, theta)
        np.testing.assert_allclose(points, exact, atol=2e-6)
        np.testing.assert_allclose(normals, exact_normals, atol=2e-6)
        found_s, found_theta, radial = self.scene.locate(points)
        np.testing.assert_allclose(found_s, s, atol=2e-6)
        np.testing.assert_allclose(found_theta, theta, atol=1e-5)
        np.testing.assert_allclose(radial, 0.25, atol=2e-6)

    def test_sections_and_entities(self):
        self.assertEqual(self.scene.section_at(0.0), 0)
        self.assertEqual(self.scene.section_at(3.0), 1)
        self.assertEqual(self.scene.section_at(23.9), 7)
        self.assertEqual(self.scene.section_of("pipe_section_0004"), 4)
        self.assertEqual(self.scene.section_of("pipe_joint_0000"), 4)
        self.assertEqual(self.scene.section_of("crack_0002"), 5)
        with self.assertRaises(common.DatasetError):
            self.scene.section_of("pipe_patch_9999")
        self.assertAlmostEqual(float(self.scene.seabed.depth(3.0, 4.0)), 10.177, places=6)

    def test_projected_area_matches_the_ray_tracer(self):
        table = fixture.object_table(self.scene.folder)
        for name in ("corrosion_0000", "corrosion_0002", "crack_0000"):
            defect = self.scene.defects[name]
            point, normal = self.scene.surface(defect.s, defect.theta)
            wanted = point[0] + 0.75 * (normal[0] + np.array([0.25, -0.1, -0.15]))
            ray = point[0] - wanted
            rpy = (0.02, -0.03, math.atan2(ray[1], ray[0]) + 0.1)
            # point the camera at the defect by choosing the mount, the vehicle stays level
            down = math.atan2(ray[2], math.hypot(ray[0], ray[1]))
            camera = common.Camera(600, 400, 90.0, (0.0, 0.0, 0.0), geometry.optical_rpy(down), 0.05, 200.0)
            centre, rotation = camera.world_pose(wanted, rpy)
            ids = fixture.object_ids(fixture.trace(camera, centre, rotation, 2), table)
            number = {v: k for k, v in table.items()}[name]
            measured = np.count_nonzero(ids == number) / 4.0
            size = projected_faces(self.scene.defect_faces(name), camera, centre, rotation)
            self.assertGreater(measured, 60.0, name)
            self.assertAlmostEqual(size["inside"] / measured, 1.0, delta=0.02, msg=name)
            self.assertAlmostEqual(size["area"], size["inside"], places=6)
            self.assertAlmostEqual(size["facing"], 1.0, delta=0.02)
            region = dataset_labels.defect_regions(ids, {number: name}, 2)[0]
            self.assertLess(math.dist(region.centre, size["centroid"]), 0.2)

    def test_missing_files_are_reported(self):
        with self.assertRaisesRegex(common.DatasetError, "generate_pipeline"):
            Scene(Path(self.folder.name) / "nothing")


class CameraTest(unittest.TestCase):
    """Pinhole model, depth coding and colour conversion."""

    def test_project_and_unproject(self):
        camera = common.Camera(1200, 800, 90.0, (0.3, 0.0, 0.0), geometry.optical_rpy(0.6), 0.05, 200.0)
        self.assertAlmostEqual(camera.focal, 600.0)
        centre, rotation = camera.world_pose((1.0, 2.0, 9.0), (0.05, -0.02, 1.1))
        points = centre + np.random.default_rng(0).uniform(-1, 1, (50, 3)) + 3.0 * rotation[:, 2]
        u, v, z = camera.project(points, centre, rotation)
        np.testing.assert_allclose(camera.unproject(u, v, z, centre, rotation), points, atol=1e-9)
        np.testing.assert_allclose(camera.body_position(centre, (0.05, -0.02, 1.1)), (1.0, 2.0, 9.0), atol=1e-12)
        # a point straight ahead of the vehicle and lower appears in the middle column, above the centre
        ahead = np.array([1.0, 2.0, 9.0]) + geometry.rpy_to_matrix(0, 0, 1.1) @ np.array([5.3, 0.0, 1.0])
        level, turn = camera.world_pose((1.0, 2.0, 9.0), (0.0, 0.0, 1.1))
        u, v, _ = camera.project(ahead[None], level, turn)
        self.assertAlmostEqual(float(u[0]), 600.0, places=6)
        self.assertLess(float(v[0]), 400.0)

    def test_depth_and_id_coding(self):
        depth = np.array([[0.0, 0.05, 1.2345], [19.9999, 700.0, np.nan]])
        np.testing.assert_allclose(common.decode_depth(common.encode_depth(depth)),
                                   np.nan_to_num(depth), atol=5.1e-5)
        ids = np.array([[0, 1, 255], [256, 4097, 65534]], dtype=np.uint16)
        np.testing.assert_array_equal(common.decode_ids(common.encode_ids(ids)), ids)

    def test_colour(self):
        codes = np.arange(256, dtype=np.uint8)
        np.testing.assert_array_equal(common.linear_to_srgb(common.srgb_to_linear(codes)), codes)
        lab = common.srgb_to_lab(np.array([[255, 255, 255], [0, 0, 0], [255, 0, 0]], dtype=np.uint8))
        np.testing.assert_allclose(lab, [[100, 0, 0], [0, 0, 0], [53.24, 80.09, 67.20]], atol=0.05)
        block = np.zeros((2, 2, 3), dtype=np.uint8)
        block[0] = 255
        self.assertEqual(common.downsample_linear(block, 2).tolist(), [[[188, 188, 188]]])
        with self.assertRaises(common.DatasetError):
            common.downsample_linear(np.zeros((3, 4, 3), dtype=np.uint8), 2)


if __name__ == "__main__":
    unittest.main()
