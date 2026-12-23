"""Scenario composer, tested with a small fake pipeline and with the real one when it exists."""

import contextlib
import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ElementTree
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import compose_scenario  # noqa: E402
from auvsim import environment, paths, scn  # noqa: E402
from auvsim import compose as composer  # noqa: E402

FRAGMENT = """<fragment>
  <looks>
    <look name="pipe_coating" rgb="0.4 0.4 0.4" roughness="0.8"/>
    <look name="sand" rgb="0.6 0.5 0.4" roughness="0.9"/>
  </looks>
  <static name="pipe_section_0000" type="cylinder">
    <dimensions radius="0.25" height="30.0"/>
    <origin xyz="0 0 0" rpy="0 1.5707963 0"/>
    <material name="Steel"/><look name="pipe_coating"/>
    <world_transform xyz="0 15 11.8" rpy="0 0 1.5707963"/>
  </static>
  <static name="seabed_0000" type="plane">
    <material name="Sand"/><look name="sand"/>
    <world_transform xyz="0 0 12.0" rpy="0 0 0"/>
  </static>
</fragment>
"""
# A pipeline that starts at (2, 3) and runs to the east.
CATALOG = {"name": "development", "seed": 11, "generator_version": "test", "length_m": 30.0,
           "diameter_m": 0.5, "water_depth_m": 12.0,
           "start_frame": {"x": 2.0, "y": 3.0, "z": 11.8, "heading_deg": 90.0}}


def make_data_root(folder):
    """Data directory with the real vehicle and profiles and a fake pipeline."""
    root = Path(folder) / "simulation"
    for name in ("vehicles", "environment"):
        shutil.copytree(paths.data_path(name), root / name)
    (root / "scenarios").mkdir()
    shutil.copy(paths.data_path(composer.SCENARIO_LIST), root / "scenarios")
    pipeline = root / "assets" / "pipelines" / "development"
    pipeline.mkdir(parents=True)
    (pipeline / "fragment.xml").write_text(FRAGMENT, encoding="utf-8")
    (pipeline / "catalog.json").write_text(json.dumps(CATALOG), encoding="utf-8")
    return root


class ComposerTest(unittest.TestCase):
    """compose() with the fake pipeline."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = make_data_root(cls.temporary.name)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def compose(self, **options):
        """Compose without writing a file; returns (result, XML root)."""
        options.setdefault("write", False)
        result = composer.compose("development", data_root=self.root, **options)
        return result, ElementTree.fromstring(result.text)

    def test_flat_and_complete(self):
        result, root = self.compose()
        self.assertEqual(root.tag, "scenario")
        self.assertEqual(scn.check_scenario(root, self.root), [])
        for pattern in (r"<include", r"\$\(", r"\$\{", r"\bnan\b", r"\binf\b"):
            self.assertIsNone(re.search(pattern, result.text), pattern)
        self.assertTrue(result.text == self.compose()[0].text, "not deterministic")
        self.assertEqual(root.find("environment/ocean/waves").get("height"), "0")
        self.assertEqual(root.find("environment/ocean/water").get("density"), "1025")
        solver = root.find("solver")
        self.assertEqual(solver.find("global_damping").get("value"), "0")
        self.assertEqual(solver.find("fluid_dynamics").get("prescaler"), "1")

    def test_no_personal_paths(self):
        text = self.compose()[0].text
        for folder in (str(self.root), self.root.as_posix(), str(Path.home())):
            self.assertFalse(folder in text, folder)

    def test_topics(self):
        _, root = self.compose(sensors="full")
        robot = root.find("robot")
        self.assertEqual(robot.get("name"), "auv")
        self.assertEqual(robot.find("ros_subscriber").get("thrusters"), "/auv/thrusters/setpoints")
        self.assertEqual(robot.find("ros_publisher").get("thrusters"), "/auv/thrusters/state")
        self.assertIsNone(robot.find("ros_base_link_transform"))   # ground truth stays out of TF
        topics = {s.get("name"): s.find("ros_publisher").attrib for s in robot.findall("sensor")}
        self.assertEqual(topics, {
            "imu": {"topic": "/auv/sensors/imu"},
            "pressure": {"topic": "/auv/sensors/pressure"},
            "dvl": {"topic": "/auv/sensors/dvl", "altitude_topic": "/auv/sensors/altitude"},
            "odometry": {"topic": "/auv/ground_truth/odometry"},
            "camera": {"topic": "/auv/sensors/camera"},
            "segmentation": {"topic": "/auv/ground_truth/segmentation"},
            "depth": {"topic": "/auv/ground_truth/depth"},
            "fls": {"topic": "/auv/sensors/fls"},
        })
        self.assertEqual([n.find("ros_service").get("topic") for n in robot.findall("light")],
                         ["/auv/lights/left", "/auv/lights/right"])
        self.assertTrue(all(float(s.get("rate")) > 0 for s in robot.findall("sensor")))

    def test_current_is_always_there(self):
        for name in environment.profile_names("current"):
            _, root = self.compose(current=name)
            fields = root.findall("environment/ocean/current")
            self.assertEqual(len(fields), 1)
            self.assertEqual(fields[0].get("type"), "uniform")
            self.assertEqual(fields[0].find("ros_subscriber").get("velocity"),
                             "/auv/environment/current_velocity")
            speed = math.dist((0, 0, 0), [float(x) for x in
                                          fields[0].find("velocity").get("xyz").split()])
            self.assertLessEqual(speed, 0.4)
            self.assertEqual(speed == 0.0, name == "calm")
        _, root = self.compose(current="steady_along")     # this pipeline runs to the east
        self.assertEqual(root.find("environment/ocean/current/velocity").get("xyz"), "0 0.2 0")

    def test_physics_only(self):
        _, root = self.compose(sensors="physics_only")
        self.assertEqual(root.findall(".//light"), [])
        kinds = {s.get("type") for s in root.iter("sensor")}
        self.assertEqual(kinds, {"imu", "pressure", "dvl", "odometry"})
        self.assertEqual([s for s in root.iter("sensor") if s.find("visual") is not None], [])

    def test_collision_world(self):
        """physics_only drops display meshes and the bodies that only cameras can see."""
        path = self.root / "assets/pipelines/development/fragment.xml"
        mesh = ('<mesh filename="vehicles/auv_white/meshes/{}.obj"/>'
                '<origin xyz="0 0 0" rpy="0 0 0"/>')
        body = ('<static name="{}" type="model"><physical>' + mesh + '</physical><visual>' + mesh
                + '</visual><material name="Steel"/><look name="sand"/>'
                  '<world_transform xyz="0 0 5" rpy="0 0 0"/></static>')
        stub = self.root / "vehicles/auv_white/meshes/collision_stub.obj"
        shutil.copy(self.root / "vehicles/auv_white/meshes/hidden.obj", stub)
        extra = (body.format("rock_0001", "duct_physics", "auv_visual")
                 + body.format("crack_0001", "collision_stub", "auv_visual"))
        try:
            path.write_text(FRAGMENT.replace("</fragment>", extra + "</fragment>"),
                            encoding="utf-8")
            _, root = self.compose(sensors="physics_only")
            names = [n.get("name") for n in root.findall("static")]
            self.assertEqual(names, ["pipe_section_0000", "seabed_0000", "rock_0001"])
            self.assertEqual(root.findall("static/visual"), [])
            _, root = self.compose()
            self.assertEqual(len(root.findall("static")), 4)
            self.assertEqual(len(root.findall("static/visual")), 2)
            _, root = self.compose(robot=False, sensors="physics_only")
            self.assertEqual(len(root.findall("static")), 4)
        finally:
            path.write_text(FRAGMENT, encoding="utf-8")
            stub.unlink()

    def test_world_only(self):
        result, root = self.compose(robot=False)
        self.assertIsNone(root.find("robot"))
        self.assertIsNone(result.robot_pose)
        self.assertEqual(len(root.findall("static")), 2)

    def test_start_pose_is_relative_to_the_pipeline(self):
        result, root = self.compose()
        # start (2, 3), heading east: 5 m before = y - 5, 8 m to the right = towards the south
        self.assertEqual(result.robot_pose["position"], [-6.0, -2.0, 1.5])
        roll, pitch, yaw = (math.degrees(v) for v in result.robot_pose["rpy"])
        self.assertAlmostEqual(roll, 10.0, places=3)
        self.assertAlmostEqual(pitch, -8.0, places=3)
        self.assertAlmostEqual(yaw, 150.0, places=3)
        self.assertEqual(root.find("robot/world_transform").get("xyz"), "-6 -2 1.5")
        result, _ = self.compose(deployment="over_pipe_aligned")
        self.assertEqual(result.robot_pose["position"], [2.0, 6.0, 10.8])
        result, _ = self.compose(deployment="offset_mid_water")
        self.assertEqual(result.robot_pose["position"][2], 6.0)

    def test_centreline_is_used_behind_the_start(self):
        table = self.root / "assets/pipelines/development/centerline.csv"
        rows = ["s,x,y,z,tx,ty,tz"] + [f"{s},2.0,{3.0 + s},{11.8 - 0.05 * s},0,1,0"
                                       for s in range(0, 31, 5)]
        table.write_text("\n".join(rows) + "\n", encoding="utf-8")
        try:
            result, _ = self.compose(deployment="over_pipe_aligned")
            self.assertEqual(result.robot_pose["position"], [2.0, 6.0, 10.65])
        finally:
            table.unlink()

    def test_lighting_profiles_change_the_lamps(self):
        _, root = self.compose(lighting="uneven_lamps")
        lumens = [float(n.find("specs").get("illuminance")) for n in root.iter("light")]
        self.assertEqual(lumens, [12 * 3000.0, 12 * 750.0])        # live_flux_factor = 12
        _, root = self.compose(lighting="harsh_lamp")
        self.assertEqual({n.find("specs").get("cone_angle") for n in root.iter("light")}, {"40"})
        _, root = self.compose(overrides=["lighting.lamps.mount=nose"])
        origins = [n.find("origin").get("xyz") for n in root.iter("light")]
        self.assertEqual(origins, ["0.262 -0.068 0", "0.262 0.068 0"])

    def test_overrides(self):
        _, root = self.compose(overrides=["water.jerlov=0.40", "sensors.camera.rate_hz=5",
                                          "deployment.depth={below_surface_m: 4}"])
        self.assertEqual(root.find("environment/ocean/water").get("jerlov"), "0.4")
        camera = next(s for s in root.iter("sensor") if s.get("name") == "camera")
        self.assertEqual(camera.get("rate"), "5")
        for wrong in ("water.jerlov=0.5", "water.jerlow=0.4", "water=1", "nothing.here=1",
                      "deployment.depth={below_surface_m: 50}", "current.velocity_m_s=[1, 0, 0]"):
            with self.assertRaises((composer.ComposeError, environment.ProfileError), msg=wrong):
                self.compose(overrides=[wrong])

    def test_wrong_names(self):
        for options in ({"water": "mud"}, {"sensors": "everything"}):
            with self.assertRaises(environment.ProfileError):
                self.compose(**options)
        with self.assertRaises(composer.ComposeError):
            composer.compose("moon", data_root=self.root)

    def test_missing_pipeline_names_the_command(self):
        with self.assertRaises(composer.MissingAssets) as caught:
            composer.compose("pipeline_1000m", data_root=self.root)
        command = "python simulation/scripts/generate_pipeline.py --preset pipeline_1000m"
        self.assertEqual(caught.exception.command, command)
        self.assertIn(command, str(caught.exception))

    def test_result_is_a_path(self):
        target = Path(self.temporary.name) / "somewhere" / "test.scn"
        result, _ = self.compose(write=True, out=target)
        self.assertEqual(os.fspath(result), str(target))
        self.assertTrue(target.read_bytes().decode("utf-8") == result.text)
        self.assertFalse(b"\r" in target.read_bytes())
        names = {composer.compose("development", data_root=self.root, **o).path.name for o in
                 ({}, {"water": "turbid"}, {"robot": False}, {"overrides": ["water.jerlov=0.4"]})}
        self.assertEqual(len(names), 4)
        self.assertIn("development.scn", names)

    def test_bad_fragments_are_found(self):
        path = self.root / "assets/pipelines/development/fragment.xml"
        cases = {
            'name="pipe_coating"/>\n    <world': 'name="pipe_coatimg"/>\n    <world',     # look
            '<material name="Steel"/>': '<material name="Steal"/>',
            'name="seabed_0000"': 'name="pipe_section_0000"',
            'xyz="0 15 11.8"': 'xyz="0 nan 11.8"',
            'xyz="0 0 12.0"': 'xyz="0 12.0"',
            'rgb="0.6 0.5 0.4"': 'rgb="0.6 0.5 0.4" texture="missing/sand.png"',
            'rgb="0.4 0.4 0.4"': 'rgb="0.4 0.4 0.4" '
                                 'texture="vehicles/auv_white/textures/AUV_white_albedo.png"',
        }
        try:
            for good, bad in cases.items():
                self.assertIn(good, FRAGMENT)
                path.write_text(FRAGMENT.replace(good, bad), encoding="utf-8")
                with self.assertRaises(composer.ComposeError, msg=bad):
                    self.compose()
        finally:
            path.write_text(FRAGMENT, encoding="utf-8")


class CommandLineTest(unittest.TestCase):
    """compose_scenario.py as a program."""

    def test_list(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(compose_scenario.main(["--list"]), 0)
        for word in ("development", "pipeline_1000m", "very_turbid", "physics_only"):
            self.assertIn(word, output.getvalue())

    def test_wrong_name_gives_exit_code_2(self):
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            self.assertEqual(compose_scenario.main(["--water", "mud"]), 2)
        self.assertIn("mud", errors.getvalue())


class CommittedScenarioTest(unittest.TestCase):
    """The committed scenarios equal a fresh composition (needs the generated pipeline)."""

    def check(self, name):
        try:
            fresh = composer.compose(name, write=False)
        except composer.MissingAssets as error:
            self.skipTest(f"pipeline not generated: {error.command}")
        path = composer.committed_file(name)
        self.assertTrue(path.is_file(), f"{path} is missing, run compose_scenario.py "
                                        "--write-defaults")
        self.assertTrue(path.read_text(encoding="utf-8") == fresh.text,
                        f"{path} is out of date, run compose_scenario.py --write-defaults")

    def test_development(self):
        self.check("development")

    def test_pipeline_1000m(self):
        self.check("pipeline_1000m")


if __name__ == "__main__":
    unittest.main()
