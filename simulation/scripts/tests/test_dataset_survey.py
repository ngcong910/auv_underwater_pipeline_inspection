"""Survey planner, waypoint files, pose logs, blocks and splits."""

import contextlib
import io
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

import plan_survey  # noqa: E402
import test_dataset_fixture as fixture  # noqa: E402
from auvsim import dataset_common as common  # noqa: E402
from auvsim import dataset_splits, dataset_survey, geometry  # noqa: E402
from auvsim.dataset_scene import Scene  # noqa: E402


def quiet(function, *args):
    """Call a command line tool without its output; returns (exit code, text)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = common.run_cli(lambda: function(*args))
    return code, out.getvalue()


class PlannerTest(unittest.TestCase):
    """The poses of an automatic survey satisfy the rules."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        root = Path(cls.folder.name)
        cls.assets, cls.rig = fixture.make_scene(root / "scene"), root / "rig"
        cls.camera = fixture.write_rig(cls.rig, 1200, 800)
        cls.scene = Scene(cls.assets)
        cls.blocks = dataset_splits.make_blocks(cls.scene.sections, [], 1)
        cls.plan = cls.make(20, 4)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    @classmethod
    def make(cls, samples, seed):
        return dataset_survey.survey_plan(cls.scene, cls.camera,
                                          dataset_survey.Settings(samples=samples, seed=seed), cls.blocks,
                                          [(0.235, -0.36, -0.04), (0.235, 0.36, -0.04)])

    def test_mix_and_ids(self):
        poses = self.plan["poses"]
        self.assertEqual([p["sample_id"] for p in poses], [f"{k:06d}" for k in range(1, 21)])
        count = self.plan["statistics"]["category"]
        self.assertEqual((count["defect"], count["normal"], count["hard_negative"]), (12, 5, 3))

    def test_a_shorter_run_has_the_same_mix(self):
        first = [p["category"] for p in self.plan["poses"][:10]]
        self.assertTrue(4 <= first.count("defect") <= 8, first)
        self.assertGreaterEqual(first.count("hard_negative"), 1)

    def test_kinds_of_views_are_balanced(self):
        statistics = self.plan["statistics"]
        self.assertEqual(set(statistics["pass"]), {"top", "left", "right"})
        self.assertGreaterEqual(min(statistics["direction"].values()), 6)
        self.assertGreaterEqual(statistics["distance"]["near"], statistics["distance"]["far"])

    def test_poses_are_plausible(self):
        for pose in self.plan["poses"]:
            p = pose["pose"]
            self.assertLessEqual(max(abs(p["roll"]), abs(p["pitch"])), math.radians(4.0) + 1e-9)
            centre, _ = self.camera.world_pose([p[k] for k in "xyz"], [p[k] for k in ("roll", "pitch", "yaw")])
            _, _, radial = self.scene.locate(centre[None])
            self.assertGreaterEqual(radial[0] - 0.25, 0.4 - 1e-3)
            self.assertLess(centre[2], 10.177 - 0.4 + 1e-3)
            if pose["target"] not in ("absent",):
                self.assertTrue(0.7 - 1e-6 <= pose["distance_m"] <= 2.5 + 1e-6, pose)
                self.assertLessEqual(pose["incidence_deg"], 60.0 + 1e-6)

    def test_defect_views_show_their_target(self):
        table = fixture.object_table(self.assets)
        number = {v: k for k, v in table.items()}
        for pose in self.plan["poses"]:
            p = pose["pose"]
            centre, rotation = self.camera.world_pose([p[k] for k in "xyz"], [p[k] for k in ("roll", "pitch", "yaw")])
            small = common.Camera(480, 320, 90.0, self.camera.position, self.camera.rpy, 0.05, 200.0)
            ids = fixture.object_ids(fixture.trace(small, centre, rotation, 2), table)
            seen = {table[k] for k in np.unique(ids).tolist() if k}
            defects = {n for n in seen if n.startswith(("crack", "corrosion"))}
            if pose["category"] == "defect":
                area = np.count_nonzero(ids == number[pose["target"]])
                self.assertGreater(area, 0, pose)
            else:
                self.assertEqual(defects, set(), pose)
            if pose["hard_kind"] == "absent":
                self.assertFalse(any(n.startswith("pipe") for n in seen))
            if pose["category"] == "normal":
                self.assertTrue(any(n.startswith(("pipe_weld", "pipe_joint", "stain")) for n in seen), pose)

    def test_every_defect_is_seen_twice(self):
        coverage = self.plan["statistics"]["views_per_defect"]
        self.assertEqual(set(coverage), set(self.scene.defects))
        self.assertGreaterEqual(sum(v >= 2 for v in coverage.values()), len(coverage) - 1)

    def test_same_seed_same_plan(self):
        self.assertEqual(self.make(6, 11), self.make(6, 11))
        self.assertNotEqual(self.make(6, 11)["poses"], self.make(6, 12)["poses"])

    def test_no_near_duplicates(self):
        kept = dataset_survey.thin_out([p["pose"] for p in self.plan["poses"]], 0.2, 8.0)
        self.assertEqual(len(kept), len(self.plan["poses"]))

    def test_command_line(self):
        out = Path(self.folder.name) / "plan.json"
        code, text = quiet(plan_survey.main, ["--assets", str(self.assets), "--rig", str(self.rig), "--samples",
                                              "5", "--out", str(out)])
        self.assertEqual(code, 0, text)
        self.assertEqual(len(common.read_json(out)["poses"]), 5)
        jobs = common.read_csv(out.with_name("plan_jobs.csv"), ("sample_id", "conditions"))
        self.assertEqual(jobs[0]["conditions"], "reference")


class GivenPosesTest(unittest.TestCase):
    """Waypoints and the log of the ROS 2 recorder."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.assets = fixture.make_scene(self.root / "scene")
        fixture.write_rig(self.root / "rig", 1200, 800)

    def tearDown(self):
        self.folder.cleanup()

    def plan(self, *arguments):
        out = self.root / "plan.json"
        code, text = quiet(plan_survey.main, ["--assets", str(self.assets), "--rig", str(self.root / "rig"),
                                              "--out", str(out), *arguments])
        return code, text, (common.read_json(out) if code == 0 else None)

    def test_waypoints_with_spacing(self):
        start = fixture.surface(np.array([2.0, 8.0]), np.array([0.0, 0.0]), 0.9)[0]
        rows = [[*point, math.degrees(fixture.HEADING)] for point in start]
        common.write_csv(self.root / "way.csv", ("x", "y", "z", "yaw_deg"), rows)
        code, text, plan = self.plan("--waypoints", str(self.root / "way.csv"), "--spacing", "1.0")
        self.assertEqual(code, 0, text)
        self.assertEqual(plan["kind"], "waypoints")
        self.assertEqual(len(plan["poses"]), 7)
        self.assertAlmostEqual(plan["poses"][3]["pose"]["yaw"], fixture.HEADING, places=6)
        self.assertEqual(plan["poses"][0]["velocity"], None)

    def test_yaw_takes_the_short_way(self):
        common.write_csv(self.root / "way.csv", ("x", "y", "z", "yaw_deg"), [[0, 0, 5, 170], [2, 0, 5, -170]])
        yaw = [math.degrees(p["yaw"]) for p in dataset_survey.read_waypoints(self.root / "way.csv", 1.0)]
        self.assertAlmostEqual(abs(yaw[1]), 180.0, places=6)

    def test_pose_log(self):
        point = fixture.surface(np.array([4.0]), np.array([0.0]), 0.9)[0][0]
        header = ("sample_id", *common.POSE_COLUMNS, *common.VELOCITY_COLUMNS, "stamp")
        rows = [["m0001", *point, 0.01, 0.02, 0.5, 0.3, 0.0, 0.0, 0.0, 0.0, 0.1, 12.5],
                ["m0002", *(point + 0.01), 0.01, 0.02, 0.5, 0.3, 0.0, 0.0, 0.0, 0.0, 0.1, 12.6],      # too close
                ["m0003", *(point + (0, 0, 0.8)), 0.0, 0.0, 0.5, 0.3, 0.0, 0.0, 0.0, 0.0, 0.1, 13.0],  # in the pipe
                ["m0004", *(point + (0.6, 0.3, -0.2)), 0.0, 0.0, 0.5, 0.3, 0.0, 0.0, 0.0, 0.0, 0.1, 14.0]]
        common.write_csv(self.root / "log.csv", header, rows)
        code, text, plan = self.plan("--pose-log", str(self.root / "log.csv"))
        self.assertEqual(code, 0, text)
        self.assertEqual([p["sample_id"] for p in plan["poses"]], ["m0001", "m0004"])
        self.assertEqual(plan["statistics"]["refused"], ["m0003"])
        self.assertEqual(plan["statistics"]["near_duplicates_skipped"], 1)
        self.assertEqual(plan["poses"][0]["velocity"]["u"], 0.3)
        self.assertEqual(plan["poses"][0]["stamp"], 12.5)

    def test_bad_input(self):
        common.write_csv(self.root / "way.csv", ("x", "y", "z", "yaw"), [[0, 0, "deep", 0]])
        self.assertEqual(self.plan("--waypoints", str(self.root / "way.csv"))[0], 2)
        common.write_csv(self.root / "way.csv", ("x", "y"), [[0, 0]])
        self.assertIn("missing column", self.plan("--waypoints", str(self.root / "way.csv"))[1])
        self.assertEqual(self.plan("--waypoints", str(self.root / "none.csv"))[0], 2)


def line(count, length=5.0, elbow_every=0):
    """Section records of a straight line, optionally with short elbows."""
    out, s = [], 0.0
    for k in range(count):
        size = 0.6 if elbow_every and k % elbow_every == elbow_every - 1 else length
        out.append({"index": k, "name": f"pipe_section_{k:04d}", "kind": "straight", "s0": s, "s1": s + size})
        s += size
    return out


def sample(name, sections, defects=(), scene="line", nearest=0.0):
    """Metadata with only the entries the split needs."""
    return {"sample_id": name, "pair_id": f"p{name}", "scene": {"id": scene}, "camera": {"width": 100, "height": 100},
            "pipeline": {"sections": [{"index": k, "pixels": n} for k, n in sections.items()], "nearest_s_m": nearest},
            "defects": [{"id": d, "asset_id": a, "section": k} for d, a, k in defects]}


class SplitTest(unittest.TestCase):
    """Blocks, assignment and leak detection."""

    def test_blocks_cover_the_line_with_guards(self):
        sections = line(200, elbow_every=9)
        blocks = dataset_splits.cut_blocks(sections, 13, 1)
        self.assertEqual((blocks[0].first, blocks[-1].last), (0, 199))
        for a, b in zip(blocks[:-1], blocks[1:]):
            self.assertEqual(b.first - a.last, 2)
            guard = sections[a.last + 1]
            self.assertGreaterEqual(guard["s1"] - guard["s0"], dataset_splits.MIN_GUARD_M)
        sizes = [b.s1 - b.s0 for b in blocks]
        self.assertLess(max(sizes) / min(sizes), 1.5)
        with self.assertRaises(common.DatasetError):
            dataset_splits.cut_blocks(line(4), 3, 1)

    def test_shares_follow_length_and_defects(self):
        sections = line(200)
        generator = np.random.default_rng(2)
        defects = [(int(k), ("crack", "corrosion")[i % 2]) for i, k in enumerate(generator.integers(0, 200, 160))]
        blocks = dataset_splits.make_blocks(sections, defects, None, (0.7, 0.15, 0.15), 1, 3)
        self.assertEqual(len(blocks), 13)
        share = {name: sum(b.s1 - b.s0 for b in blocks if b.split == name) for name in common.SPLITS}
        total = sum(share.values())
        self.assertAlmostEqual(share["train"] / total, 0.70, delta=0.06)
        self.assertAlmostEqual(share["val"] / total, 0.15, delta=0.05)
        again = dataset_splits.make_blocks(sections, defects, None, (0.7, 0.15, 0.15), 1, 3)
        self.assertEqual([b.split for b in blocks], [b.split for b in again])
        single = dataset_splits.make_blocks(line(8), [], None)
        self.assertEqual([b.split for b in single], ["train"])

    def test_assignment_excludes_mixed_views(self):
        blocks = {"line": [dataset_splits.Block(0, "train", 0, 3, 0, 20),
                           dataset_splits.Block(1, "test", 5, 8, 25, 45)]}
        samples = [sample("a", {1: 900, 2: 50}), sample("b", {3: 900, 4: 900}), sample("c", {6: 500, 4: 3}),
                   sample("d", {}, nearest=7.0), sample("e", {}, nearest=22.0),
                   sample("f", {2: 900}, [("crack_1", "x", 6)])]
        assignment, excluded = dataset_splits.assign_samples(samples, blocks)
        self.assertEqual(assignment, {"train": ["a", "d"], "val": [], "test": ["c"]})
        self.assertEqual(set(excluded), {"b", "e", "f"})
        self.assertEqual(dataset_splits.overlaps(assignment, samples), [])

    def test_leaks_are_found(self):
        samples = [sample("a", {1: 900}, [("crack_1", "x", 1)]), sample("b", {1: 900}),
                   sample("c", {7: 900}, [("crack_9", "x", 7)])]
        found = dataset_splits.overlaps({"train": ["a"], "val": ["b"], "test": ["c", "a"]}, samples)
        text = "\n".join(found)
        for part in ("sample a", "section line 1", "defect asset x", "defect line crack_1", "pair pa"):
            self.assertIn(part, text)
        self.assertIn("no metadata", "\n".join(dataset_splits.overlaps({"train": ["zz"]}, samples)))


class DistanceOptionTest(unittest.TestCase):
    """Settings.with_distance and the close-up rig."""

    def test_range(self):
        settings = dataset_survey.Settings().with_distance(0.5, 1.0)
        self.assertEqual(settings.distance_m, (0.5, 1.0))
        self.assertAlmostEqual(settings.closeup_m[1], 0.65)
        self.assertEqual(settings.first_view_m, 1.0)
        for near, far in ((0.3, 1.0), (1.0, 0.8), (0.4, 1.0)):
            with self.assertRaises(common.DatasetError):
                dataset_survey.Settings().with_distance(near, far)

    def test_closeup_rig_differs_only_in_the_lens(self):
        vehicle = Path(__file__).resolve().parents[2] / "vehicles" / "auv_white"
        wide = common.Camera.read(vehicle / "rig" / "camera.csv")
        narrow = common.Camera.read(vehicle / "rig_closeup" / "camera.csv")
        self.assertEqual((wide.hfov_deg, narrow.hfov_deg), (90.0, 50.0))
        self.assertEqual(narrow, type(wide)(**{**vars(wide), "hfov_deg": 50.0}))
        for name in ("lamps_boom.csv", "lamps_nose.csv"):
            self.assertEqual((vehicle / "rig" / name).read_bytes(),
                             (vehicle / "rig_closeup" / name).read_bytes())


class GeometryRuleTest(unittest.TestCase):
    """Clearance test of the planner."""

    def test_clearance(self):
        with tempfile.TemporaryDirectory() as folder:
            scene = Scene(fixture.make_scene(Path(folder) / "scene"))
            camera = common.Camera(1200, 800, 90.0, (0.3, 0.0, 0.0), geometry.optical_rpy(0.61), 0.05, 200.0)
            planner = dataset_survey.Planner(scene, camera, dataset_survey.Settings(), dataset_splits.make_blocks(
                scene.sections, [], 1))
            right = np.array([-math.sin(fixture.HEADING), math.cos(fixture.HEADING), 0.0])

            def above(height, side=0.0):
                return fixture.surface(np.array(6.0), np.array(0.0), height)[0] + side * right

            level = (0.0, 0.0, fixture.HEADING)
            poses = np.array([above(0.8), above(0.3), above(0.3, 2.0), above(-0.2, 2.0), above(-5.0, 2.0), above(9.4)])
            self.assertEqual(planner.clear(poses, np.array([level] * 6)).tolist(),
                             [True, False, True, False, False, False])


if __name__ == "__main__":
    unittest.main()
