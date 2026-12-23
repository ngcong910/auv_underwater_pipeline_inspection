"""Tests of the crack, corrosion and stain generator (shapes, label meshes, textures)."""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auvsim import defects, pipe_textures  # noqa: E402

TEXEL = (0.25, 0.33)
MAX_PX = 1024
ALL = [("crack", s) for s in defects.CRACK_SUBTYPES] + \
      [("corrosion", s) for s in defects.CORROSION_SUBTYPES]


def layouts(count=4):
    """Yield (class, subtype, shape, texel, layout) for a few seeds of every subtype."""
    for cls, subtype in ALL:
        done = 0
        for seed in range(40):
            shape = defects.make_shape(cls, subtype, np.random.default_rng([7, seed]))
            texel = defects.texel_for(shape, TEXEL, MAX_PX)
            try:
                layout = defects.PatchLayout(shape, texel, MAX_PX)
            except defects.LayoutError:
                continue
            yield cls, subtype, shape, texel, layout
            done += 1
            if done == count:
                break
        assert done == count, subtype


def triangle_areas(points, faces):
    a, b, c = (points[faces[:, k]] for k in range(3))
    ab, ac = b - a, c - a
    return 0.5 * (ab[:, 0] * ac[:, 1] - ac[:, 0] * ab[:, 1])


class Shapes(unittest.TestCase):
    """Vector shapes have the documented sizes."""

    def test_sizes_are_inside_the_documented_limits(self):
        for cls, subtype in ALL:
            rule = defects.SIZE_RULES[subtype]
            for seed in range(12):
                shape = defects.make_shape(cls, subtype, np.random.default_rng([1, seed]))
                with self.subTest(subtype=subtype, seed=seed):
                    if cls == "crack":
                        # the path of a jagged crack is a little longer than its end-to-end length
                        self.assertGreaterEqual(shape.length_mm, 0.98 * rule.length[2])
                        self.assertLessEqual(shape.length_mm, 1.35 * rule.length[3])
                        self.assertGreaterEqual(shape.narrowest_mm, 0.3 - 1e-9)
                        self.assertLessEqual(shape.width_max_mm, 6.0 + 1e-9)
                    else:
                        self.assertGreaterEqual(shape.length_mm, 0.4 * rule.length[2])
                        self.assertLessEqual(shape.length_mm, 1.15 * rule.length[3])

    def test_small_cracks_are_common(self):
        rng = np.random.default_rng(5)
        lengths = [defects.lognormal(rng, defects.SIZE_RULES["longitudinal"].length)
                   for _ in range(600)]
        self.assertLess(np.median(lengths), 260.0)
        self.assertLess(np.mean(np.array(lengths) > 600.0), 0.08)
        self.assertTrue(all(60.0 <= x <= 900.0 for x in lengths))

    def test_orientation_of_directed_subtypes(self):
        for subtype, expected in (("longitudinal", 0.0), ("circumferential", 90.0)):
            for seed in range(8):
                shape = defects.make_crack(subtype, np.random.default_rng([2, seed]))
                points = shape.lines[0][0]
                run = points[-1] - points[0]
                angle = math.degrees(math.atan2(abs(run[1]), abs(run[0])))
                self.assertLess(abs(angle - expected), 16.0, (subtype, seed))

    def test_same_seed_same_shape(self):
        for cls, subtype in ALL + [("stain", s) for s in defects.STAIN_SUBTYPES]:
            a, b = (defects.make_shape(cls, subtype, np.random.default_rng(11)) for _ in range(2))
            c = defects.make_shape(cls, subtype, np.random.default_rng(12))
            self.assertEqual(a.bounds(), b.bounds())
            self.assertEqual(a.area_mm2(), b.area_mm2())
            self.assertNotEqual(a.area_mm2(), c.area_mm2())

    def test_crack_faces_do_not_fold(self):
        for subtype in defects.CRACK_SUBTYPES:
            for seed in range(6):
                shape = defects.make_crack(subtype, np.random.default_rng([3, seed]))
                q = shape.quads()
                d1, d2 = q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]
                area = 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
                folded = np.abs(area[area < 0]).sum() / np.abs(area).sum()
                self.assertLess(folded, 0.01, (subtype, seed))


class Labels(unittest.TestCase):
    """The label mesh covers exactly the vector shape."""

    @classmethod
    def setUpClass(cls):
        cls.cases = list(layouts())

    def test_label_area_equals_vector_area(self):
        for _, subtype, shape, _, layout in self.cases:
            points, _, faces = layout.label()
            ratio = np.abs(triangle_areas(points, faces)).sum() / shape.area_mm2()
            self.assertAlmostEqual(ratio, 1.0, delta=0.03, msg=subtype)

    def test_label_triangles_lie_inside_the_shape(self):
        for cls, subtype, shape, _, layout in self.cases:
            if cls != "corrosion":
                continue
            points, _, faces = layout.label()
            inside = defects.inside_rings(points[faces].mean(1), shape.rings())
            self.assertGreater(inside.mean(), 0.995, subtype)

    def test_texel_rule_and_texture_size(self):
        for cls, subtype, shape, texel, layout in self.cases:
            self.assertLessEqual(max(layout.size), MAX_PX)
            self.assertEqual(layout.size[0] % 4, 0, "rows are uploaded with 4-byte alignment")
            if cls == "crack":
                self.assertLessEqual(3.0 * texel, shape.narrowest_mm + 1e-9, subtype)

    def test_patch_and_label_use_the_same_texture_position(self):
        """Every label point must map to the texel that shows the same place in the patch."""
        for _, subtype, _, _, layout in self.cases:
            points, uv, faces = layout.label()
            middle, at = points[faces].mean(1), uv[faces].mean(1)
            px = at * layout.size
            found = np.zeros(len(middle), dtype=bool)
            for cell in layout.cells:
                x0, y0, x1, y1 = layout.rectangle(cell)
                expected = layout.uv(cell, middle) * layout.size
                inside = (middle >= (x0, y0)).all(1) & (middle <= (x1, y1)).all(1)
                found |= inside & (np.abs(expected - px).max(1) < 0.02)
            self.assertTrue(found.all(), subtype)

    def test_patch_covers_the_shape_with_a_margin(self):
        for cls, subtype, shape, _, layout in self.cases:
            points, _, faces = layout.patch([])
            triangles = points[faces]
            low, high = triangles.min(1), triangles.max(1)
            sample = shape.quads().mean(1) if shape.lines else np.vstack(shape.rings())
            for offset in ((0, 0), (8, 0), (-8, 0), (0, 8), (0, -8)):
                p = sample + offset
                covered = np.array([((low <= q) & (high >= q)).all(1).any() for q in p])
                self.assertTrue(covered.all(), (subtype, offset))
            self.assertGreater(defects.MARGIN_MM[cls], 8.0)

    def test_facets_follow_the_pipe(self):
        """Triangles must stay small around the pipe, or they would sink into the patch."""
        for _, subtype, _, _, layout in self.cases:
            for points, _, faces in (layout.label(), layout.patch([])):
                height = np.ptp(points[faces][:, :, 1], axis=1).max()
                sagitta = height ** 2 / (8 * 250.0)
                self.assertLess(sagitta, 0.28, (subtype, height))


class Textures(unittest.TestCase):
    """Painted patches keep the background at the border and show the defect inside."""

    def setUp(self):
        rng = np.random.default_rng(0)
        coating = pipe_textures.COATINGS["epoxy_grey_green"]
        albedo, normal = pipe_textures.coating_texture(coating, 3, (512, 256), 5000.0,
                                                       500.0 * math.pi)
        self.base = pipe_textures.SectionTexture(albedo, normal, 5000.0, 500.0 * math.pi)
        self.rng = rng

    def paint(self, cls, subtype, seed=2):
        shape = defects.make_shape(cls, subtype, np.random.default_rng([4, seed]))
        texel = max(defects.texel_for(shape, TEXEL, MAX_PX), 0.3)
        layout = defects.PatchLayout(shape, texel, MAX_PX)
        canvas = layout.canvas
        base = defects.Painted(*self.base.sample(canvas.x + 1200.0, canvas.y + 90.0))
        return layout, base, defects.PAINTERS[cls](canvas, base, shape,
                                                   np.random.default_rng([4, seed, 1]), 1.0)

    def test_border_equals_the_pipe_texture(self):
        for cls, subtype in (("crack", "short"), ("corrosion", "localized"), ("stain", "algae")):
            layout, base, painted = self.paint(cls, subtype)
            g = defects.GUTTER_PX
            frame = np.ones(layout.canvas.shape, dtype=bool)
            frame[g + 2:-g - 2, g + 2:-g - 2] = False
            self.assertLess(np.abs(painted.rgb - base.rgb)[frame].max(), 1.5, subtype)
            self.assertLess(np.abs(painted.sx - base.sx)[frame].max(), 0.02, subtype)

    def test_crack_opening_is_dark(self):
        layout, base, painted = self.paint("crack", "short", 3)
        cover, _ = layout.canvas.coverage(layout.shape)
        opening = painted.rgb[cover > 0.95].mean()
        self.assertLess(opening, 0.35 * base.rgb.mean())

    def test_corrosion_is_reddish(self):
        layout, _, painted = self.paint("corrosion", "localized", 5)
        cover, _ = layout.canvas.coverage(layout.shape)
        red, _, blue = painted.rgb[cover > 0.95].mean(0)
        self.assertGreater(red, 1.6 * blue)

    def test_sampling_matches_the_texture_at_texel_centres(self):
        w, h = 512, 256
        columns, rows = np.arange(100, 140), np.arange(60, 90)
        along = (columns + 0.5) / w * 5000.0
        arc = (0.5 - (rows + 0.5) / h) * 500.0 * math.pi
        rgb, _, _ = self.base.sample(along, arc)
        self.assertLess(np.abs(rgb - self.base.albedo[np.ix_(rows, columns)]).max(), 0.6)

    def test_noise_is_periodic(self):
        field = pipe_textures.noise((128, 256), (100.0, 200.0), np.random.default_rng(1), (6, 60))
        inside = np.abs(np.diff(field, axis=1)).max()
        self.assertLess(np.abs(field[:, 0] - field[:, -1]).max(), 1.5 * inside)
        self.assertAlmostEqual(float(field.std()), 1.0, places=3)

    def test_normal_map_round_trip(self):
        sx, sy = np.meshgrid(np.linspace(-1.2, 1.2, 9), np.linspace(-0.8, 0.8, 7))
        back = pipe_textures.decode_normal(pipe_textures.encode_normal(sx, sy))
        self.assertLess(np.abs(back[0] - sx).max(), 0.05)
        self.assertLess(np.abs(back[1] - sy).max(), 0.05)


if __name__ == "__main__":
    unittest.main()
