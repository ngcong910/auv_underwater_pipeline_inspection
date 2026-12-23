"""Conditions, shader overlay, and the complete chain with the stand-in of the capture tool."""

import contextlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
for folder in (SCRIPTS, SCRIPTS / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import apply_synthetic_degradation  # noqa: E402
import capture_pairs  # noqa: E402
import export_annotations  # noqa: E402
import make_shader_overlay  # noqa: E402
import split_dataset  # noqa: E402
import test_dataset_fixture as fixture  # noqa: E402
import validate_dataset  # noqa: E402
import visualize_labels  # noqa: E402
from auvsim import dataset_capture, dataset_checks, dataset_metadata, dataset_schema, dataset_shaders  # noqa: E402
from auvsim import dataset_common as common  # noqa: E402

SCHEMA_FILE = SCRIPTS.parent / "dataset" / "metadata.schema.json"


def quiet(function, *args):
    """Call a command line tool without its output; returns (exit code, text)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = common.run_cli(lambda: function([str(a) for a in args]))
    return code, out.getvalue()


class ConditionTest(unittest.TestCase):
    """Balanced choice of water and light."""

    def setUp(self):
        generator = np.random.default_rng(0)
        self.poses = [{"sample_id": f"{k:06d}", "distance_m": float(d)}
                      for k, d in enumerate(generator.uniform(0.7, 2.5, 400))]
        self.table = dataset_capture.CONDITION_TABLE

    def test_balance_and_distance_limits(self):
        chosen = dataset_capture.assign_conditions(self.poses, self.table, 1)
        limit = {row[:2]: row[3] for row in self.table}
        for pose in self.poses:
            allowed = limit[chosen[pose["sample_id"]]]
            self.assertTrue(allowed is None or pose["distance_m"] <= allowed)
        count = Counter(chosen.values())
        self.assertEqual(set(count), set(limit))
        for water in {row[0] for row in self.table}:
            shares = [count[row[:2]] / row[2] for row in self.table if row[0] == water]
            self.assertLess(max(shares) / min(shares), 1.5, water)
        waters = Counter(water for water, _ in chosen.values())
        self.assertGreater(min(waters.values()), 0.06 * len(self.poses))

    def test_shorter_run_gets_the_same_conditions(self):
        full = dataset_capture.assign_conditions(self.poses, self.table, 1)
        part = dataset_capture.assign_conditions(self.poses[:50], self.table, 1)
        self.assertEqual({k: full[k] for k in part}, part)
        self.assertNotEqual(full, dataset_capture.assign_conditions(self.poses, self.table, 2))

    def test_profiles_and_lamp_sets(self):
        with tempfile.TemporaryDirectory() as folder:
            fixture.write_rig(folder)
            conditions = dataset_capture.Conditions({row[:2] for row in self.table}, folder)
            keys = {name: conditions.lamp_key(name) for name in conditions.lighting}
            self.assertEqual(keys["daylight"], keys["very_low_ambient"])
            self.assertNotEqual(keys["daylight"], keys["uneven_lamps"])
            self.assertNotEqual(keys["daylight"], keys["harsh_lamp"])
            row = dict(zip(dataset_capture.CONDITION_COLUMNS, conditions.row("reference", "clear", "reference_rig")))
            self.assertEqual(row["particles"], 0.0)
            lamps, normal = conditions.lamps["reference_rig"], conditions.lamps["daylight"]
            for key in ("x", "y", "z", "roll", "pitch", "yaw"):
                self.assertEqual([lamp[key] for lamp in lamps], [lamp[key] for lamp in normal])
            self.assertGreater(lamps[0]["lumens"], normal[0]["lumens"])
            row = dict(zip(dataset_capture.CONDITION_COLUMNS, conditions.row("a", "turbid", "very_low_ambient")))
            self.assertEqual((row["particles"], row["exposure_mode"]), (0.7, "capped"))
            self.assertGreater(row["exposure_value"], 0.0)


class ShaderTest(unittest.TestCase):
    """Corrected copy of the shader folder."""

    def test_only_two_lines_change(self):
        source = dataset_shaders.default_source()
        with tempfile.TemporaryDirectory() as folder:
            code, text = quiet(make_shader_overlay.main, "--out", Path(folder) / "copy")
            self.assertEqual(code, 0, text)
            copy = Path(folder) / "copy"
            self.assertEqual(Path(text.strip().splitlines()[-1]), copy.resolve())
            names = {p.name for p in source.iterdir() if p.is_file()}
            self.assertEqual({p.name for p in copy.iterdir()} - {dataset_shaders.MARKER}, names)
            different = [n for n in names if (source / n).read_bytes() != (copy / n).read_bytes()]
            self.assertEqual(different, ["lighting.frag"])
            before = (source / "lighting.frag").read_text(encoding="utf-8").splitlines()
            after = (copy / "lighting.frag").read_text(encoding="utf-8").splitlines()
            changed = [(a, b) for a, b in zip(before, after) if a != b]
            self.assertEqual(len(before), len(after))
            self.assertEqual(len(changed), 2)
            self.assertTrue(all("1.0/(" in b for _, b in changed))
            dataset_shaders.make_overlay(copy)            # an existing overlay can be refreshed

    def test_other_library_versions_are_refused(self):
        good = "".join(f"{old}\n" for old, _ in dataset_shaders.REPLACEMENTS)
        self.assertNotIn("dist*dist;", dataset_shaders.corrected(good).replace("(dist*dist);", ""))
        for text in ("", good + good, good.replace("dist*dist", "(dist*dist)")):
            with self.assertRaises(common.DatasetError):
                dataset_shaders.corrected(text)

    def test_foreign_folder_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "notes.txt").write_text("mine")
            with self.assertRaises(common.DatasetError):
                dataset_shaders.make_overlay(folder)


class MeasurementTest(unittest.TestCase):
    """Numbers used for alignment, visibility and duplicates."""

    @staticmethod
    def picture(seed=0, shape=(240, 360)):
        generator = np.random.default_rng(seed)
        import cv2
        out = np.zeros((*shape, 3), dtype=np.float32)
        for size, weight in ((4, 0.2), (12, 0.35), (40, 0.45)):
            noise = generator.random((shape[0] // size + 3, shape[1] // size + 3, 3)).astype(np.float32)
            out += weight * cv2.resize(noise, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
        return np.clip(out * 255, 0, 255).astype(np.uint8)

    def test_shift_between_different_conditions(self):
        import cv2
        reference = self.picture()
        light = common.srgb_to_linear(reference)
        veil = np.linspace(0.02, 0.30, 360, dtype=np.float32)[None, :, None]
        for dx, dy in ((0.0, 0.0), (3.0, -2.0), (0.8, 1.4)):
            matrix = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
            moved = cv2.warpAffine(light, matrix, (360, 240), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            degraded = common.linear_to_srgb(moved * (0.05, 0.22, 0.18) + veil)
            x, y, peak = dataset_checks.pair_shift(reference, degraded)
            self.assertGreater(peak, dataset_checks.MIN_PEAK)
            self.assertLess(math.hypot(x - dx, y - dy), 0.3, (dx, dy, x, y))
        _, _, peak = dataset_checks.pair_shift(reference, self.picture(9))
        self.assertLess(peak, dataset_checks.MIN_PEAK)

    def test_duplicates_need_the_same_detail(self):
        import cv2
        glow = np.exp(-((np.arange(360) - 180) / 90.0) ** 2)[None, :, None] * 150 + 40

        def view(seed, dx=0):
            sand = cv2.resize(self.picture(seed), (720, 480))[100:340, 100 + dx:460 + dx]
            return np.clip(glow + 0.12 * (sand.astype(float) - 128), 0, 255).astype(np.uint8)

        def result(name, image):
            out = dataset_checks.SampleResult(name)
            out.reference_hash = dataset_checks.perceptual_hash(image)
            out.thumbnail = dataset_checks.thumbnail(image)
            out.detail = dataset_checks.detail_picture(image)
            return out

        first, moved, elsewhere = view(1), view(1, 6), view(2)
        coarse = float(np.sum(dataset_checks.thumbnail(first) * dataset_checks.thumbnail(elsewhere)))
        self.assertGreater(coarse, 0.985)   # the light alone makes two places look the same
        options = {"max_bits": 64}
        self.assertEqual(len(dataset_checks.near_duplicates(
            [result("a", first), result("b", moved)], **options)), 1)
        self.assertEqual(dataset_checks.near_duplicates(
            [result("a", first), result("b", elsewhere)], **options), [])

    def test_jpeg_grid_is_recognised(self):
        from PIL import Image
        picture = self.picture(3)
        stream = io.BytesIO()
        Image.fromarray(picture).save(stream, "JPEG", quality=60)
        damaged = np.asarray(Image.open(io.BytesIO(stream.getvalue())))
        self.assertLess(dataset_checks.block_artefacts(picture), 1.1)
        self.assertGreater(dataset_checks.block_artefacts(damaged), dataset_checks.MAX_BLOCK_RATIO)

    def test_visibility_rule(self):
        rule = dataset_metadata.VisibilityRule()
        self.assertEqual(rule.classify(None, None, 100), "not_visible")
        self.assertEqual(rule.classify(1.0, 9.0, 900), "not_visible")
        self.assertEqual(rule.classify(30.0, 9.0, 2), "not_visible")
        self.assertEqual(rule.classify(30.0, 9.0, 900), "clear")
        order = [rule.classify(d, 9.0, 900) for d in (1, 3, 8, 30)]
        self.assertEqual(order, ["not_visible", "barely_visible", "degraded", "clear"])

    def test_contrast(self):
        lab = np.zeros((20, 20, 3), dtype=np.float32)
        lab[..., 0] = 50.0
        mask = np.zeros((20, 20), dtype=bool)
        mask[8:12, 8:12] = True
        lab[mask] = (47.0, 4.0, 0.0)
        self.assertEqual(dataset_metadata.contrast(lab, mask, ~mask), {"delta_e": 5.0, "cnr": 20.0})
        slope = lab + (np.linspace(0.0, 30.0, 20, dtype=np.float32)[None, :, None] * (1.0, 0.2, 0.0)).astype(np.float32)
        result = dataset_metadata.contrast(slope, mask, ~mask)
        self.assertAlmostEqual(result["delta_e"], 5.0, places=1)
        self.assertGreater(result["cnr"], 15.0)
        self.assertEqual(dataset_metadata.contrast(lab, mask, np.zeros_like(mask)), {"delta_e": None, "cnr": None})


class ChainTest(unittest.TestCase):
    """plan -> capture -> export -> split -> validate, without a GPU."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.assets = fixture.make_scene(cls.root / "scene")
        cls.rig = cls.root / "rig"
        fixture.write_rig(cls.rig, 240, 160)
        (cls.root / "world.scn").write_text("<scenario/>")
        cls.old = os.environ.get("FAKE_SCENE_DIR")
        os.environ["FAKE_SCENE_DIR"] = str(cls.assets)
        cls.dataset = cls.root / "dataset"
        cls.options = ["--scenario", "development", "--samples", 6, "--seed", 5, "--assets", cls.assets, "--rig",
                       cls.rig, "--dataset-dir", cls.dataset, "--scenario-file", cls.root / "world.scn",
                       "--tool", SCRIPTS / "tests" / "test_dataset_fixture.py", "--jobs", 1, "--rgb-scale", 2]
        code, text = quiet(capture_pairs.main, *cls.options, "--dry-run")
        assert code == 0 and "dry run" in text and not (cls.dataset / "degraded").exists(), text
        cls.code, cls.text = quiet(capture_pairs.main, *cls.options, "--limit", 4)
        cls.layout = common.Layout(cls.dataset)

    @classmethod
    def tearDownClass(cls):
        if cls.old is None:
            os.environ.pop("FAKE_SCENE_DIR", None)
        else:
            os.environ["FAKE_SCENE_DIR"] = cls.old
        cls.temporary.cleanup()

    def copy(self):
        """Private copy of the dataset for tests that damage something."""
        target = Path(tempfile.mkdtemp(dir=self.root)) / "dataset"
        shutil.copytree(self.dataset, target, ignore=shutil.ignore_patterns("shader_overlay"))
        return common.Layout(target)

    def validate(self, layout):
        """Exit code and text of validate_dataset.py."""
        return quiet(validate_dataset.main, "--dataset-dir", layout.root, "--jobs", 1)

    def test_01_all_files_exist(self):
        self.assertEqual(self.code, 0, self.text)
        self.assertEqual(self.layout.samples(), ["000001", "000002", "000003", "000004"])
        self.assertTrue(all(self.layout.is_finished(s) for s in self.layout.samples()))
        self.assertFalse(list(self.layout.runs.glob("*/batch_*/lamps_*/out")), "raw pictures are removed")

    def test_02_pictures_and_masks(self):
        for sample in self.layout.samples():
            reference = common.read_png(self.layout.reference(sample), "RGB")
            degraded = common.read_png(self.layout.degraded(sample), "RGB")
            self.assertEqual(reference.shape, (160, 240, 3))
            self.assertFalse(np.array_equal(reference, degraded))
            masks = {c: common.read_png(self.layout.mask(sample, c), "L") for c in common.CLASSES}
            for mask in masks.values():
                self.assertEqual(mask.shape, (160, 240))
                self.assertTrue(set(np.unique(mask).tolist()) <= {0, 255})
            self.assertFalse(((masks["crack"] | masks["corrosion"]) & ~masks["pipeline"]).any())

    def test_03_metadata(self):
        schema = dataset_schema.load(SCHEMA_FILE)
        for sample in self.layout.samples():
            metadata = common.read_json(self.layout.metadata(sample))
            self.assertEqual(dataset_schema.errors(metadata, schema), [])
            self.assertLess(metadata["checks"]["pipe_radius_error_mm"] or 0.0, 1.0)
            self.assertLess(metadata["checks"]["label_offset_px"] or 0.0, dataset_checks.MAX_LABEL_OFFSET_PX)
            self.assertEqual(metadata["degradation"]["synthetic"], [])
            self.assertEqual(metadata["reference"]["water"]["profile"], "clear")
            self.assertEqual(metadata["reference"]["water"]["particle_count"], 0)
            self.assertEqual(metadata["rendering"]["shader"]["overlay"], "lamp_inverse_square")
            for defect in metadata["defects"]:
                expected = defect["projected_area_px"] * defect["visible_fraction"]
                self.assertAlmostEqual(defect["visible_area_px"], expected,
                                       delta=0.12 * defect["visible_area_px"] + 1.0)

    def test_04_valid_and_resumable(self):
        code, text = self.validate(self.layout)
        self.assertEqual(code, 0, text)
        self.assertIn("PASSED", text)
        stamp = self.layout.degraded("000001").stat().st_mtime_ns
        code, text = quiet(capture_pairs.main, *self.options, "--limit", 5)
        self.assertEqual(code, 0, text)
        self.assertIn("4 already captured, 1 to do", text)
        self.assertEqual(len(self.layout.samples()), 5)
        self.assertEqual(self.layout.degraded("000001").stat().st_mtime_ns, stamp)

    def test_05_other_plan_is_refused(self):
        options = [5 if o == 5 else o for o in self.options]
        options[options.index("--seed") + 1] = 6
        code, text = quiet(capture_pairs.main, *options, "--limit", 4)
        self.assertEqual(code, 2)
        self.assertIn("another plan", text)

    def test_06_export_alone_gives_the_same_labels(self):
        layout = self.copy()
        before = {s: layout.annotation(s).read_bytes() for s in layout.samples()}
        for sample in layout.samples():
            layout.annotation(sample).unlink()
            layout.mask(sample, "pipeline").unlink()
        code, text = quiet(export_annotations.main, "--dataset-dir", layout.root, "--assets", self.assets, "--jobs", 1)
        self.assertEqual(code, 0, text)
        self.assertEqual({s: layout.annotation(s).read_bytes() for s in layout.samples()}, before)

    def test_07_split_and_pictures_for_people(self):
        layout = self.copy()
        code, text = quiet(split_dataset.main, "--dataset-dir", layout.root)
        self.assertEqual(code, 0, text)
        self.assertEqual((layout.splits / "train.txt").read_text().split(), layout.samples())
        code, text = quiet(visualize_labels.main, "--dataset-dir", layout.root, "--sheet", layout.root / "s.jpg",
                           "--out", layout.root / "overlay", "--count", 3, "--width", 120, "--max-bytes", 60000)
        self.assertEqual(code, 0, text)
        self.assertLess((layout.root / "s.jpg").stat().st_size, 60001)
        self.assertEqual(len(list((layout.root / "overlay").glob("*.png"))), 3)

    def test_08_damage_is_found(self):
        def swap_pair(layout):
            shutil.copyfile(layout.reference("000002"), layout.degraded("000001"))
            shutil.copyfile(layout.reference("000002"), layout.reference("000001"))

        def grey_mask(layout):
            mask = common.read_png(layout.mask("000002", "pipeline")).copy()
            mask[mask > 0] = 200
            common.write_png(layout.mask("000002", "pipeline"), mask)

        def moved_mask(layout):
            mask = common.read_png(layout.mask("000002", "pipeline"))
            common.write_png(layout.mask("000002", "pipeline"), np.roll(mask, 9, axis=0))

        def two_points(layout):
            document = common.read_json(layout.annotation("000003"))
            document["shapes"][0]["points"] = document["shapes"][0]["points"][:2]
            common.write_json(layout.annotation("000003"), document)

        def no_seed(layout):
            metadata = common.read_json(layout.metadata("000003"))
            del metadata["seeds"]
            common.write_json(layout.metadata("000003"), metadata)

        def jpeg(layout):
            from PIL import Image
            Image.open(layout.reference("000001")).save(layout.root / "x.jpg", quality=95)
            shutil.move(layout.root / "x.jpg", layout.reference("000001"))

        def pose(layout):
            metadata = common.read_json(layout.metadata("000002"))
            metadata["checks"]["pair_position_difference_m"] = 0.01
            common.write_json(layout.metadata("000002"), metadata)

        for change, words in ((swap_pair, "identical"), (grey_mask, "other values"), (moved_mask, "agree only"),
                              (two_points, "distinct points"), (no_seed, "'seeds' is missing"),
                              (jpeg, "not a PNG"), (pose, "different camera poses"),
                              (lambda layout: layout.mask("000004", "crack").unlink(), "is missing")):
            with self.subTest(words):
                layout = self.copy()
                change(layout)
                code, text = self.validate(layout)
                self.assertEqual(code, 1, text)
                self.assertIn(words, text)

    def test_09_duplicates_and_leaks_are_found(self):
        layout = self.copy()
        for name in ("degraded", "reference", "annotation", "metadata"):
            path = getattr(layout, name)
            shutil.copyfile(path("000001"), path("000009"))
        for name in common.CLASSES:
            shutil.copyfile(layout.mask("000001", name), layout.mask("000009", name))
        for name in ("annotation", "metadata"):
            path = getattr(layout, name)("000009")
            path.write_text(path.read_text().replace("000001", "000009"))
        layout.splits.mkdir(exist_ok=True)
        names = [s for s in layout.samples() if s != "000009"]
        (layout.splits / "train.txt").write_text("\n".join(names))
        (layout.splits / "val.txt").write_text("000009")
        (layout.splits / "test.txt").write_text("")
        code, text = self.validate(layout)
        self.assertEqual(code, 1)
        self.assertIn("DUPLICATE 000001 and 000009", text)
        self.assertIn("LEAK", text)

    def test_10_synthetic_copy(self):
        out = self.root / "synthetic"
        before = {s: common.sha256(self.layout.degraded(s)) for s in self.layout.samples()}
        options = ["--dataset-dir", self.dataset, "--out", out, "--preset", "medium", "--seed", 3, "--copy-labels"]
        code, text = quiet(apply_synthetic_degradation.main, *options)
        self.assertEqual(code, 0, text)
        self.assertIn("not a validated", text)
        self.assertEqual({s: common.sha256(self.layout.degraded(s)) for s in self.layout.samples()}, before)
        layout = common.Layout(out)
        schema = dataset_schema.load(SCHEMA_FILE)
        for sample in layout.samples():
            metadata = common.read_json(layout.metadata(sample))
            self.assertEqual(dataset_schema.errors(metadata, schema), [])
            self.assertEqual([e["effect"] for e in metadata["degradation"]["synthetic"]],
                             ["motion_blur", "defocus_blur", "backscatter", "sensor_noise"])
            self.assertNotEqual(common.sha256(layout.degraded(sample)), before[sample])
        self.assertEqual(quiet(apply_synthetic_degradation.main, *options)[0], 2, "existing pictures stay")
        self.assertEqual(quiet(apply_synthetic_degradation.main, "--dataset-dir", self.dataset, "--out",
                               self.dataset)[0], 2)
        code, text = self.validate(layout)
        self.assertEqual(code, 0, text)

    def test_11_record_holds_the_pose_of_the_picture(self):
        record = common.read_json(self.layout.record("000001"))
        row = record["views"]["degraded"]["log"]
        camera = common.Camera.from_dict(record["camera"])
        metres, degrees = dataset_capture.pose_error(row, camera, record["plan"]["pose"])
        self.assertLess(metres, 1e-6)
        self.assertLess(degrees, 1e-6)
        moved = dict(row, cam_x=str(float(row["cam_x"]) + 0.02))
        self.assertAlmostEqual(dataset_capture.pose_error(moved, camera, record["plan"]["pose"])[0], 0.02, places=6)
        json.dumps(record)


if __name__ == "__main__":
    unittest.main()
