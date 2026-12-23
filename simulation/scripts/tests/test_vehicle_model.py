"""Vehicle description, allocation matrix, meshes and generated files."""

import csv
import math
import re
import shutil
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import generate_vehicle  # noqa: E402
from auvsim import geometry, paths, vehicle_mesh  # noqa: E402
from auvsim.vehicle import Vehicle, unwrap  # noqa: E402

# Moves the thrusters must be able to make: sign of the force of T1..T8 for +1 on one axis.
PATTERNS = {
    "Fx": ([1, 1, 1, 1, 0, 0, 0, 0], 0),
    "Fy": ([1, -1, -1, 1, 0, 0, 0, 0], 1),
    "Fz": ([0, 0, 0, 0, 1, 1, 1, 1], 2),
    "Mx": ([0, 0, 0, 0, -1, 1, -1, 1], 3),
    "My": ([0, 0, 0, 0, -1, -1, 1, 1], 4),
    "Mz": ([1, -1, 1, -1, 0, 0, 0, 0], 5),
}


class VehicleFileTest(unittest.TestCase):
    """vehicle.yaml itself."""

    def test_every_number_has_a_source(self):
        vehicle = Vehicle.load()          # raises when a source or a reason is missing
        self.assertEqual(len(vehicle.thrusters), 8)
        with self.assertRaises(ValueError):
            unwrap({"mass": 3.0})
        with self.assertRaises(ValueError):
            unwrap({"mass": {"value": 3.0, "source": "guess", "reason": "x"}})
        with self.assertRaises(ValueError):
            unwrap({"mass": {"value": 3.0, "source": "assumption"}})

    def test_header_says_that_nothing_was_measured(self):
        text = (paths.data_path("vehicles/auv_white/vehicle.yaml")).read_text(encoding="utf-8")
        self.assertIn("NO MEASUREMENT OF THE REAL ROBOT", text)
        self.assertIn("CHƯA CÓ SỐ ĐO NÀO CỦA ROBOT THẬT", text)

    def test_drag_build_up_gives_the_target(self):
        drag = Vehicle.load().data["drag"]
        total = sum(np.array(row["area_m2"]) * np.array(row["cd"]) for row in drag["build_up"])
        np.testing.assert_allclose(total, drag["cd_area_m2"], rtol=0.03)


class AllocationTest(unittest.TestCase):
    """The 6x8 matrix and the thrust model."""

    def setUp(self):
        self.vehicle = Vehicle.load()
        self.matrix = self.vehicle.allocation_matrix()

    def test_matrix_against_plain_arithmetic(self):
        data = self.vehicle.data
        gx, gy, gz = data["hydrostatics"]["center_of_gravity_m"]
        t = data["thrusters"]
        n2 = (t["max_speed_rpm"] / 60.0) ** 2
        torque = t["torque_coefficient"] * 1025.0 * n2 * t["propeller_diameter_m"] ** 5
        ratio = torque / t["static_thrust_forward_n"]
        for i, unit in enumerate(t["units"]):
            x, y, z = unit["position_m"]
            fx, fy, fz = unit["direction"]
            s = -1.0 if unit["handedness"] == "right" else 1.0
            x, y, z = x - gx, y - gy, z - gz
            column = [fx, fy, fz, y * fz - z * fy + s * ratio * fx,
                      z * fx - x * fz + s * ratio * fy, x * fy - y * fx + s * ratio * fz]
            np.testing.assert_allclose(self.matrix[:, i], column, atol=1e-6)

    def test_signs_per_axis(self):
        for name, (pattern, axis) in PATTERNS.items():
            wrench = self.matrix @ np.array(pattern, dtype=float)
            self.assertGreater(wrench[axis], 0.0, name)
            strong = np.array([1, 1, 1, 0.27, 0.27, 0.27])
            others = np.delete(wrench / strong, axis)
            self.assertLess(np.abs(others).max(), 0.35 * wrench[axis] / strong[axis] + 1e-9, name)
        self.assertEqual(np.linalg.matrix_rank(self.matrix), 6)

    def test_vertical_thrusters_give_no_yaw(self):
        for name in ("Fz", "Mx", "My"):
            wrench = self.matrix @ np.array(PATTERNS[name][0], dtype=float)
            self.assertAlmostEqual(wrench[5], 0.0, places=9, msg=name)
        # one wrong propeller would be visible
        flipped = self.matrix[:, 4:].copy()
        flipped[5, 0] *= -1.0
        self.assertGreater(abs(flipped.sum(1)[5]), 0.01)

    def test_yaw_reaction_torque_cancels(self):
        wrench = self.matrix @ np.array(PATTERNS["Mz"][0], dtype=float)
        np.testing.assert_allclose(wrench[:5], 0.0, atol=1e-9)

    def test_thrust_model(self):
        model = self.vehicle.thruster_model
        self.assertAlmostEqual(model.force(1.0), 11.5, places=9)
        self.assertAlmostEqual(model.force(-1.0), -0.78 * 11.5, places=9)
        self.assertAlmostEqual(model.force(0.5), 11.5 / 4.0, places=9)
        self.assertAlmostEqual(model.force(7.0), 11.5, places=9)
        self.assertAlmostEqual(model.torque(1.0) / 11.5, model.torque_per_force, places=9)


class RobotFileTest(unittest.TestCase):
    """auv_white.scn, rig files and thrusters.yaml."""

    @classmethod
    def setUpClass(cls):
        cls.vehicle = Vehicle.load()
        cls.robot = ElementTree.parse(cls.vehicle.folder / "auv_white.scn").getroot().find("robot")

    def test_generated_text_files_are_up_to_date(self):
        for path, text in generate_vehicle.text_files(self.vehicle).items():
            self.assertTrue(path.is_file(), path)
            self.assertTrue(path.read_text(encoding="utf-8") == text,
                            f"{path} is out of date, run generate_vehicle.py")

    def test_thrusters_yaml_is_plain_yaml(self):
        path = paths.repo_root() / generate_vehicle.THRUSTERS_YAML
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        np.testing.assert_allclose(np.array(data["allocation_matrix"]["matrix"], dtype=float),
                                   self.vehicle.allocation_matrix(), atol=1e-8)
        self.assertEqual([t["name"] for t in data["thrusters"]],
                         ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"])
        for key in ("water_density_kg_m3", "mass_kg", "added_mass_kg"):
            self.assertIsInstance(data[key], float)
        for value in data["thruster_model"].values():
            self.assertIsInstance(value, float)

    def test_thrusters_push_along_their_direction(self):
        actuators = self.robot.findall("actuator")
        self.assertEqual([a.get("name") for a in actuators], [f"T{i}" for i in range(1, 9)])
        for actuator, thruster in zip(actuators, self.vehicle.thrusters):
            rpy = [float(x) for x in actuator.find("origin").get("rpy").split()]
            axis = geometry.rpy_to_matrix(*rpy)[:, 0]
            np.testing.assert_allclose(axis, thruster.direction, atol=1e-7)
            right = actuator.find("propeller").get("right") == "true"
            inverted = actuator.find("specs").get("inverted_setpoint") == "true"
            self.assertEqual(right, thruster.right_handed)
            self.assertNotEqual(right, inverted)      # a positive command pushes along +direction
            mesh = actuator.find("propeller/mesh").get("filename")
            self.assertIn("right" if right else "left", mesh)
            self.assertAlmostEqual(float(actuator.find("watchdog").get("timeout")), 0.5)
            self.assertEqual(actuator.find("thrust_model").get("type"), "fluid_dynamics")

    def test_camera_looks_forward_and_down(self):
        camera = next(s for s in self.robot.findall("sensor") if s.get("name") == "camera")
        rpy = [float(x) for x in camera.find("origin").get("rpy").split()]
        rotation = geometry.rpy_to_matrix(*rpy)
        tilt = math.radians(35.0)
        np.testing.assert_allclose(rotation[:, 2], [math.cos(tilt), 0, math.sin(tilt)], atol=1e-7)
        np.testing.assert_allclose(rotation[:, 0], [0, 1, 0], atol=1e-7)     # image right
        self.assertGreater(rotation[2, 1], 0.0)                              # image down

    def test_lamps_aim_at_the_camera_axis(self):
        tilt = math.radians(35.0)
        target = np.array([0.300, 0.0, 0.0]) + 1.3 * np.array([math.cos(tilt), 0, math.sin(tilt)])
        for mount in ("boom", "nose"):
            path = self.vehicle.folder / "rig" / f"lamps_{mount}.csv"
            with open(path, encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["name"] for r in rows], ["lamp_left", "lamp_right"])
            for row in rows:
                position = np.array([float(row[k]) for k in "xyz"])
                axis = geometry.rpy_to_matrix(*(float(row[k]) for k in ("roll", "pitch", "yaw")))
                np.testing.assert_allclose(axis[:, 2], geometry.unit(target - position), atol=1e-6)
            self.assertLess(float(rows[0]["y"]), 0.0)
            self.assertGreater(float(rows[1]["y"]), 0.0)

    def test_noise_vectors_have_three_numbers(self):
        imu = next(s for s in self.robot.findall("sensor") if s.get("name") == "imu")
        for element, name in (("noise", "angle"), ("noise", "angular_velocity"),
                              ("noise", "linear_acceleration"), ("range", "angular_velocity"),
                              ("range", "linear_acceleration")):
            self.assertEqual(len(imu.find(element).get(name).split()), 3, name)
        dvl = next(s for s in self.robot.findall("sensor") if s.get("name") == "dvl")
        self.assertEqual(dvl.find("specs").get("beam_positive_z"), "true")


class StaleFileTest(unittest.TestCase):
    """`generate_vehicle.py --check` notices every kind of damaged mesh or texture."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.vehicle = Vehicle.load()
        self.folder = Path(temporary.name) / "auv_white"
        shutil.copytree(self.vehicle.folder, self.folder)
        self.vehicle.folder = self.folder

    def problems(self):
        return generate_vehicle.meshes_out_of_date(self.vehicle)

    def test_texture(self):
        self.assertEqual(self.problems(), [])
        texture = self.folder / "textures" / "auv_white_albedo.png"
        texture.write_bytes(texture.read_bytes()[:-1] + b"x")
        self.assertIn("differs from its source", " ".join(self.problems()))
        texture.unlink()
        self.assertIn("is missing", " ".join(self.problems()))

    def test_texture_coordinates(self):
        mesh = self.folder / "meshes" / "auv_visual.obj"
        lines = mesh.read_text(encoding="utf-8").splitlines()
        mesh.write_text("\n".join("vt 0.5 0.5" if line.startswith("vt ") else line
                                  for line in lines) + "\n", encoding="utf-8")
        self.assertIn("other texture coordinates", " ".join(self.problems()))


class MeshTest(unittest.TestCase):
    """Generated meshes."""

    @classmethod
    def setUpClass(cls):
        cls.vehicle = Vehicle.load()
        cls.folder = cls.vehicle.folder / "meshes"
        cls.mesh = {name: geometry.read_obj(cls.folder / f"{name}.obj") for name in
                    ("hull_physics", "duct_physics", "lamp_physics", "propeller_right",
                     "propeller_left", "auv_visual", "hidden")}

    def test_solid_meshes_are_closed_and_outward(self):
        for name in ("hull_physics", "duct_physics", "lamp_physics", "propeller_right",
                     "propeller_left"):
            mesh = self.mesh[name]
            self.assertEqual(geometry.open_edges(mesh), 0, name)
            self.assertGreater(geometry.solid_properties(mesh)[0], 0.0, name)
            self.assertIsNotNone(mesh.normals, name)

    def test_hull_is_convex_and_small(self):
        hull = self.mesh["hull_physics"]
        self.assertLessEqual(len(hull.faces), 400)
        normal, _ = geometry.face_normals_areas(hull)
        offset = np.einsum("ij,ij->i", normal, hull.triangles()[:, 0])
        self.assertLess((hull.vertices @ normal.T - offset).max(), 2e-5)
        # one vertex line per position and one normal per vertex
        text = (self.folder / "hull_physics.obj").read_text(encoding="ascii")
        corners = set(re.findall(r"(\d+)//(\d+)", text))
        positions = re.findall(r"^v .*$", text, re.M)
        self.assertEqual(len(positions), len(set(positions)))
        self.assertEqual(len(corners), len(positions))

    def test_hull_encloses_the_drawn_fairing(self):
        shell = vehicle_mesh.DrawnShell(paths.repo_root() / self.vehicle.data["shell"]["mesh"])
        hull = self.mesh["hull_physics"]
        normal, _ = geometry.face_normals_areas(hull)
        offset = np.einsum("ij,ij->i", normal, hull.triangles()[:, 0])
        points = np.concatenate([p.vertices for p in shell.centre_line_pieces()])
        self.assertLess((points @ normal.T - offset).max(), 0.004)
        # the numbers in vehicle.yaml are the ones of the drawing
        for thruster in self.vehicle.thrusters:
            drawn = np.array([0, 0, -1.0]) if thruster.direction[2] > 0.5 else thruster.direction
            blades = shell.propeller(thruster.position + 0.005 * drawn, drawn)
            self.assertEqual(vehicle_mesh.propeller_is_right_handed(blades),
                             thruster.right_handed, thruster.name)
            np.testing.assert_allclose(
                [np.hypot(blades.vertices[:, 1], blades.vertices[:, 2]).max()],
                [self.vehicle.thruster_model.diameter / 2.0], atol=0.0015)

    def test_propellers(self):
        for name, right in (("propeller_right", True), ("propeller_left", False)):
            mesh = self.mesh[name]
            self.assertEqual(vehicle_mesh.propeller_is_right_handed(mesh), right)
            np.testing.assert_allclose(geometry.solid_properties(mesh)[1], 0.0, atol=1e-4)
            size = np.ptp(mesh.vertices, axis=0)
            self.assertLess(size[0], 0.02)              # thin along the shaft (+X)
            self.assertGreater(size[1:].min(), 0.05)

    def test_visual_mesh(self):
        mesh = self.mesh["auv_visual"]
        self.assertIsNotNone(mesh.uvs)
        self.assertGreater(mesh.uvs.min(), 0.0)
        self.assertLess(mesh.uvs.max(), 1.0)
        cells = {(int(u * 4), int(v * 2)) for u, v in mesh.uvs.mean(axis=1)}
        self.assertNotIn(vehicle_mesh.ATLAS["prop_gray"], cells)        # propellers are actuators
        self.assertLess(len(mesh.faces), 40000)
        self.assertEqual(len(self.mesh["hidden"].faces), 1)
        for name in ("auv_visual", "hull_physics", "hidden"):
            text = (self.folder / f"{name}.obj").read_text(encoding="ascii")
            self.assertFalse("mtllib" in text or "usemtl" in text, name)

    def test_camera_does_not_see_the_robot(self):
        position, rpy = self.vehicle.sensor_mounts()["camera"]
        local = (self.mesh["auv_visual"].triangles() - np.array(position)) \
            @ geometry.rpy_to_matrix(*rpy)
        focal = 600.0
        for corner in range(3):
            x, y, z = local[:, corner].T
            ahead = z > 0.005
            inside = (np.abs(x[ahead]) * focal < 600.0 * z[ahead]) \
                & (np.abs(y[ahead]) * focal < 400.0 * z[ahead])
            self.assertFalse(inside.any())


if __name__ == "__main__":
    unittest.main()
