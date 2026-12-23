"""Masks, polygons and LabelMe documents of auvsim.dataset_labels."""

import json
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auvsim import dataset_labels as labels  # noqa: E402
from auvsim.dataset_metadata import centre_offset  # noqa: E402


def drawn(shape, *steps):
    """Mask made with a drawing function per step."""
    mask = np.zeros(shape, dtype=np.uint8)
    for step in steps:
        step(mask)
    return mask > 0


class ClassTest(unittest.TestCase):
    """Entity names and the coverage rule."""

    def test_names(self):
        self.assertEqual(labels.classes_of("pipe_section_0003"), ("pipeline",))
        self.assertEqual(labels.classes_of("pipe_weld_0001"), ("pipeline",))
        self.assertEqual(labels.classes_of("stain_0004"), ("pipeline",))
        self.assertEqual(labels.classes_of("crack_0010"), ("pipeline", "crack"))
        self.assertEqual(labels.classes_of("corrosion_0010"), ("pipeline", "corrosion"))
        for name in ("seabed_0001", "rock_0001", "plant_0002", "", "auv"):
            self.assertEqual(labels.classes_of(name), ())

    def test_one_sample_of_nine_is_enough(self):
        ids = np.zeros((6, 9), dtype=np.uint16)
        ids[2, 5] = 7          # last sample of pixel (0, 1)
        ids[3:6, 6:9] = 5
        masks = labels.class_masks(ids, {5: "pipe_section_0000", 7: "crack_0000"}, 3)
        self.assertEqual(np.argwhere(masks["crack"]).tolist(), [[0, 1]])
        self.assertEqual(np.argwhere(masks["pipeline"]).tolist(), [[0, 1], [1, 2]])
        self.assertFalse(masks["corrosion"].any())

    def test_regions_are_per_instance(self):
        ids = np.zeros((30, 30), dtype=np.uint16)
        ids[0:3, 0:9], ids[12:15, 12:18], ids[24:27, 24:27] = 2, 3, 4
        names = {2: "crack_0000", 3: "corrosion_0001", 4: "pipe_weld_0000"}
        regions = labels.defect_regions(ids, names, 3)
        self.assertEqual([(r.name, r.label, r.pixels, r.samples, r.truncated) for r in regions],
                         [("corrosion_0001", "corrosion", 2, 18, False), ("crack_0000", "crack", 3, 27, True)])

    def test_wrong_scale_is_refused(self):
        with self.assertRaises(ValueError):
            labels.reduce_any(np.zeros((10, 9), dtype=bool), 3)


class PolygonTest(unittest.TestCase):
    """Polygons give the mask back and are never degenerate."""

    def check(self, mask, agreement=1.0):
        rings = labels.mask_polygons(mask, agreement)
        for ring in rings:
            self.assertGreaterEqual(len({tuple(p) for p in ring.tolist()}), 3)
            self.assertGreater(labels.polygon_area(ring), 0.0)
            self.assertTrue((ring >= 0).all() and (ring[:, 0] <= mask.shape[1]).all()
                            and (ring[:, 1] <= mask.shape[0]).all())
        raster = labels.polygons_raster(rings, *mask.shape)
        if agreement == 1.0:
            self.assertEqual(int(np.count_nonzero(raster != mask)), 0)
        else:
            self.assertGreaterEqual(labels.iou(raster, mask), agreement - 1e-9)
        return rings

    def test_single_pixel(self):
        mask = np.zeros((9, 9), dtype=bool)
        mask[4, 6] = True
        ring, = self.check(mask)
        self.assertTrue(((ring > (6, 4)) & (ring < (7, 5))).all())

    def test_one_pixel_lines_in_every_direction(self):
        for end in ((55, 20), (55, 38), (30, 39), (2, 35), (30, 0), (55, 1)):
            with self.subTest(end=end):
                mask = drawn((40, 60), lambda m, e=end: cv2.line(m, (30, 20), e, 1, 1))
                rings = self.check(mask)
                self.assertEqual(len(rings), 1)

    def test_thin_cracks_with_branches_and_loops(self):
        generator = np.random.default_rng(5)
        for trial in range(60):
            points = np.stack([generator.integers(0, 60, (3, 5)), generator.integers(0, 40, (3, 5))], 2)
            with self.subTest(trial=trial):
                self.check(drawn((40, 60), lambda m, p=points: cv2.polylines(m, list(p.astype(np.int32)),
                                                                             False, 1, 1)))

    def test_holes_and_islands(self):
        mask = drawn((80, 120), lambda m: cv2.circle(m, (40, 40), 30, 1, -1),
                     lambda m: cv2.circle(m, (30, 35), 8, 0, -1), lambda m: cv2.circle(m, (52, 48), 9, 0, -1),
                     lambda m: cv2.circle(m, (52, 48), 3, 1, -1), lambda m: cv2.circle(m, (100, 40), 12, 1, -1))
        rings = self.check(mask)
        self.assertEqual(len(rings), 3)          # disc with two holes, disc inside a hole, second disc

    def test_tiny_holes_only_vanish_in_large_islands(self):
        small = np.ones((9, 9), dtype=bool)
        small[4, 4] = False
        self.check(small)
        large = np.ones((60, 60), dtype=bool)
        large[30, 30] = False
        self.assertEqual(len(labels.mask_polygons(large, 1.0)[0]), 4)
        large[10:12, 10:13] = False
        raster = labels.polygons_raster(labels.mask_polygons(large, 1.0), 60, 60)
        self.assertEqual(int(np.count_nonzero(raster != large)), 1)

    def test_picture_border(self):
        mask = np.ones((20, 30), dtype=bool)
        self.assertEqual(len(self.check(mask)), 1)
        mask[5:9, 7:12] = False
        self.check(mask)

    def test_other_rasteriser_agrees(self):
        mask = drawn((60, 90), lambda m: cv2.ellipse(m, (45, 30), (35, 14), 20, 0, 360, 1, -1),
                     lambda m: cv2.circle(m, (45, 30), 5, 0, -1))
        out = np.zeros(mask.shape, dtype=np.uint8)
        for ring in labels.mask_polygons(mask, 1.0):
            cv2.fillPoly(out, [ring.astype(np.int32).reshape(-1, 1, 2)], 1)
        self.assertTrue(np.array_equal(out > 0, mask))

    def test_long_outlines_are_simplified(self):
        mask = drawn((400, 600), lambda m: cv2.fillPoly(m, [np.array([[0, 130], [599, 40], [599, 190], [0, 330]],
                                                                     dtype=np.int32)], 1))
        exact, simple = labels.mask_polygons(mask, 1.0)[0], self.check(mask, 0.995)[0]
        self.assertLess(len(simple), len(exact) / 10)

    def test_empty_mask(self):
        self.assertEqual(labels.mask_polygons(np.zeros((5, 5), dtype=bool)), [])


class CentreOffsetTest(unittest.TestCase):
    """Distance between a label and the projected defect."""

    def test_only_the_slide_along_the_crack_is_explained(self):
        mask = np.zeros((60, 800), dtype=bool)
        mask[30, 50:750] = True
        centre = (400.0, 30.5)
        slid, beside = (401.3, 30.5), (400.0, 31.8)
        self.assertAlmostEqual(centre_offset(mask, centre, slid, 0.9956), 0.0, places=6)
        self.assertAlmostEqual(centre_offset(mask, centre, slid, 1.0), 1.3, places=6)
        self.assertAlmostEqual(centre_offset(mask, centre, beside, 0.9956), 1.3, places=6)
        self.assertGreater(centre_offset(mask, centre, (410.0, 30.5), 0.9956), 8.0)


class DocumentTest(unittest.TestCase):
    """LabelMe files: content, groups and the strict checker."""

    def setUp(self):
        self.pipe = drawn((80, 120), lambda m: cv2.rectangle(m, (0, 20), (119, 60), 1, -1))
        crack = drawn((80, 120), lambda m: cv2.line(m, (10, 30), (40, 38), 1, 1),
                      lambda m: cv2.line(m, (44, 39), (60, 50), 1, 1))
        rust = drawn((80, 120), lambda m: cv2.circle(m, (85, 40), 9, 1, -1))
        self.masks = {"pipeline": self.pipe, "crack": crack, "corrosion": rust}
        self.regions = [labels.DefectRegion("crack_0004", "crack", crack, 100, False),
                        labels.DefectRegion("corrosion_0002", "corrosion", rust, 900, False)]
        self.document, self.scores = labels.annotate(self.masks, self.regions, "../degraded/7.png")

    def test_content(self):
        document = json.loads(json.dumps(self.document))
        self.assertEqual(labels.check_document(document, 120, 80, "../degraded/7.png"), [])
        self.assertIsNone(document["imageData"])
        self.assertEqual([s["label"] for s in document["shapes"]], ["pipeline", "corrosion", "crack", "crack"])
        cracks = [s for s in document["shapes"] if s["label"] == "crack"]
        self.assertEqual({s["description"] for s in cracks}, {"crack_0004"})
        self.assertEqual(len({s["group_id"] for s in cracks}), 1)
        self.assertEqual(len({s["group_id"] for s in document["shapes"]}), 3)
        self.assertEqual(self.scores["crack"], 1.0)
        drawn_masks = labels.document_masks(document)
        for name, mask in self.masks.items():
            self.assertGreater(labels.iou(drawn_masks[name], mask), 0.99, name)

    def test_checker_finds_mistakes(self):
        def broken(change):
            document = json.loads(json.dumps(self.document))
            change(document)
            return labels.check_document(document, 120, 80, "../degraded/7.png")

        def two_points(d):
            d["shapes"][1]["points"] = d["shapes"][1]["points"][:2]

        def flat(d):
            d["shapes"][1]["points"] = [[1, 1], [5, 5], [9, 9]]

        for name, change in {
                "missing key": lambda d: d.pop("shapes"), "embedded image": lambda d: d.update(imageData="abc"),
                "wrong size": lambda d: d.update(imageWidth=121), "two points": two_points, "no area": flat,
                "other file": lambda d: d.update(imagePath="../degraded/8.png"),
                "backslash": lambda d: d.update(imagePath="..\\degraded\\7.png"),
                "label": lambda d: d["shapes"][0].update(label="rust"),
                "type": lambda d: d["shapes"][0].update(shape_type="line"),
                "group": lambda d: d["shapes"][0].update(group_id="a"),
                "flag": lambda d: d["shapes"][0].update(flags={"a": 1}),
                "outside": lambda d: d["shapes"][0]["points"].append([500.0, 5.0]),
                "nan": lambda d: d["shapes"][0]["points"].append([float("nan"), 5.0])}.items():
            with self.subTest(name):
                self.assertTrue(broken(change))


if __name__ == "__main__":
    unittest.main()
