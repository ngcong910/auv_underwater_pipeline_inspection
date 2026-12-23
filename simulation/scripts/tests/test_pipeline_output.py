"""Tests of the files written by the pipeline generator.

A tiny pipeline is generated into a temporary folder for every run.  The folders of the presets are
checked too when they exist (they are not part of the repository); set AUV_SKIP_GENERATED=1 to
leave them out.
"""

import json
import math
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auvsim import centerline, objio, paths, pipeline, seabed  # noqa: E402

BUDGET = {"tiny": 80_000, "development": 80_000, "pipeline_1000m": 450_000}
MATERIALS = {"Steel", "Sand", "Rock", "Plant"}


def tiny_preset(seed=77):
    """Return a 17 m pipeline with small textures (a few seconds to generate)."""
    preset = pipeline.load_preset("development")
    preset.update(name="tiny", seed=seed)
    preset["route"] = {"total_length_m": 17.0, "elements": [
        {"straight_m": 9.5}, {"elbow_deg": -35.0}, {"straight_m": 6.0}]}
    preset["defects"] = {"free_sections": 0.0,
                         "crack": {"hairline": 1, "short": 1, "longitudinal": 1},
                         "corrosion": {"pitting": 1, "localized": 1}}
    preset["stains"] = {"algae": 1, "rub_mark": 1}
    preset["textures"].update(section_px=[512, 256], sand_px=256)
    preset["seabed"].update(skirt_m=60.0)
    return preset


class Generated:
    """A generated folder read back from disk."""

    def __init__(self, folder, data_root):
        self.folder, self.data_root = Path(folder), Path(data_root)
        self.catalog = json.loads((self.folder / "catalog.json").read_text(encoding="utf-8"))
        self.fragment = ElementTree.parse(self.folder / "fragment.xml").getroot()
        self.line = centerline.read_centerline(self.folder / "centerline.csv")
        self.bodies = {b.get("name"): b for b in self.fragment.findall("static")}
        self.radius = 0.5 * self.catalog["diameter_m"]
        self._cache = {}

    def file(self, name):
        return Path(os.path.normpath(self.data_root / name))

    def mesh(self, name, part="visual"):
        """Return a mesh in the world frame."""
        body = self.bodies[name]
        node = body.find(part) if body.find(part) is not None else body.find("physical")
        path = node.find("mesh").get("filename")
        if path not in self._cache:
            self._cache[path] = objio.read_obj(self.file(path))
        origin = [float(v) for v in body.find("world_transform").get("xyz").split()]
        return self._cache[path].translated(origin)

    def frame(self, s):
        at = self.line["s"]
        i = np.clip(np.searchsorted(at, s, side="right") - 1, 0, len(at) - 2)
        w = ((s - at[i]) / (at[i + 1] - at[i]))[:, None]
        c, t, u = (self.line[k][i] + w * (self.line[k][i + 1] - self.line[k][i]) for k in "ctu")
        return c, t / np.linalg.norm(t, axis=1, keepdims=True), u, np.cross(t, u)

    def surface_coordinates(self, points):
        """Return (s, theta, distance from the axis) of points close to the pipe."""
        a, b = self.line["c"][:-1], self.line["c"][1:]
        at, middle = self.line["s"], points.mean(0)
        size = np.linalg.norm(points - middle, axis=1).max() + 1.5
        first = np.flatnonzero(np.linalg.norm(0.5 * (a + b) - middle, axis=1) < size)
        a, b, start, length = a[first], b[first], at[first], np.diff(at)[first]
        edge = b - a
        size2 = (edge ** 2).sum(1)
        s, theta, r = (np.empty(len(points)) for _ in range(3))
        for k in range(0, len(points), 512):
            p = points[k:k + 512]
            w = np.clip(((p[:, None] - a) * edge).sum(2) / size2, 0, 1)
            off = p[:, None] - a - w[..., None] * edge
            i = (off ** 2).sum(2).argmin(1)
            row = np.arange(len(p))
            s[k:k + 512] = start[i] + w[row, i] * length[i]
            _, _, u, n = self.frame(s[k:k + 512])
            radial = off[row, i]
            r[k:k + 512] = np.linalg.norm(radial, axis=1)
            theta[k:k + 512] = np.arctan2((radial * n).sum(1), (radial * u).sum(1))
        return s, theta, r


class OutputChecks:
    """Checks that hold for every generated pipeline (mixed into the test cases below)."""

    made: Generated

    # ------------------------------------------------------------------------------ pipe
    def test_pipe_is_one_closed_tube(self):
        """Neighbouring sections share identical rings: no gap, no branch, two closed ends."""
        g, faces, vertices, previous, worst = self.made, [], [], None, 0.0
        for section in g.catalog["sections"]:
            mesh = g.mesh(section["name"])
            keep = np.ones(len(mesh.v), dtype=bool)
            tube = self._tube_vertices(section)
            columns = tube // section["rings"]
            keep[tube:tube + self._strip_vertices(section)] = False  # hidden shadow strip
            ids = np.arange(len(mesh.v)) + sum(len(v) for v in vertices)
            grid = ids[:tube].reshape(section["rings"], columns)
            if previous is not None:
                ring, points = previous
                gap = np.linalg.norm(mesh.v[:columns] - points, axis=1).max()
                worst = max(worst, float(gap))
                grid[0] = ring
            grid[:, -1] = grid[:, 0]  # seam at the bottom
            ids[:tube] = grid.ravel()
            used = keep[mesh.f].all(1)
            faces.append(ids[mesh.f[used]])
            vertices.append(mesh.v)
            previous = (grid[-1], mesh.v[tube - columns:tube])
        self.assertLess(worst, 1e-6, "joint mismatch in metres")
        # the closing heads repeat the end rings: weld them by position
        points, welded = np.vstack(vertices), np.vstack(faces)
        _, inverse = np.unique(np.round(points[np.unique(welded)], 5), axis=0,
                               return_inverse=True)
        table = np.zeros(len(points), dtype=np.int64)
        table[np.unique(welded)] = inverse.reshape(-1)
        closed = table[welded]
        closed = closed[(closed[:, 0] != closed[:, 1]) & (closed[:, 1] != closed[:, 2])
                        & (closed[:, 0] != closed[:, 2])]
        self.assertEqual(len(objio.open_edges(closed)), 0, "the pipe surface has open edges")

    def _tube_vertices(self, section):
        segments = pipeline.load_preset(self.made.catalog["name"])["pipe"]["segments"] \
            if self.made.catalog["name"] != "tiny" else tiny_preset()["pipe"]["segments"]
        return section["rings"] * (segments + 1)

    def _strip_vertices(self, section):
        last = len(self.made.catalog["sections"]) - 1
        return pipeline.hidden_vertices(section["kind"], section["s1_m"] - section["s0_m"],
                                        section["rings"], section["id"] == 0,
                                        section["id"] == last)

    def test_pipe_radius_and_outward_normals(self):
        """Ring radius error below 2 micrometres, facet error below 1.6 mm (elbow chords)."""
        g = self.made
        ring_error = axis_error = 0.0
        for section in g.catalog["sections"]:
            mesh = g.mesh(section["name"])
            tube = self._tube_vertices(section)
            self.assertEqual(objio.outward_fraction(mesh), 1.0, section["name"])
            rings = mesh.v[:tube].reshape(section["rings"], -1, 3)
            centres = rings[:, :-1].mean(1)
            radius = np.linalg.norm(rings - centres[:, None], axis=2)
            ring_error = max(ring_error, float(np.abs(radius - g.radius).max()))
            axis_error = max(axis_error, float(g.surface_coordinates(centres)[2].max()))
            inside = mesh.f[(mesh.f < tube).all(1)]
            _, _, middle = g.surface_coordinates(mesh.v[inside].mean(1))
            self.assertLess(float(np.abs(middle - g.radius).max()), 0.0016, section["name"])
        self.assertLess(ring_error, 2e-6)
        self.assertLess(axis_error, 2e-5, "ring centres must lie on centerline.csv")

    def test_hidden_strip_is_inside_the_pipe_and_above_the_sand(self):
        g = self.made
        ground = np.vstack([g.mesh(n).v for n in g.bodies if n.startswith("seabed_0")])
        for section in g.catalog["sections"][:3] + g.catalog["sections"][-3:]:
            mesh = g.mesh(section["name"])
            first = self._tube_vertices(section)
            points = mesh.v[first:first + self._strip_vertices(section)]
            self.assertTrue((mesh.n[first:first + len(points), 2] > 0.99).all(), "faces down")
            _, _, r = g.surface_coordinates(points)
            self.assertLess(float(r.max()), g.radius - 5e-4, section["name"])
            for q in points[::4]:
                below = ground[np.linalg.norm(ground[:, :2] - q[:2], axis=1) < 0.25]
                self.assertLess(q[2], np.median(below[:, 2]) + 0.02, section["name"])

    def test_hidden_strip_follows_the_pipe_between_its_rings(self):
        """The long edges of the strip run 0-5 mm inside the pipe wall, in the bends too."""
        g = self.made
        for section in g.catalog["sections"][1:-1]:  # the end sections add rings in the heads
            mesh = g.mesh(section["name"])
            first = self._tube_vertices(section)
            rings = mesh.v[first:first + self._strip_vertices(section)].reshape(-1, 2, 3)
            _, _, r = g.surface_coordinates((0.5 * (rings[:-1] + rings[1:])).reshape(-1, 3))
            self.assertLess(float(r.max()), g.radius, section["name"])
            self.assertGreater(float(r.min()), g.radius - 0.005, section["name"])

    def test_sections_form_one_line(self):
        sections, s = self.made.catalog["sections"], 0.0
        for k, section in enumerate(sections):
            self.assertEqual(section["id"], k)
            self.assertAlmostEqual(section["s0_m"], s, places=4)
            s = section["s1_m"]
        self.assertAlmostEqual(s, self.made.catalog["length_m"], places=3)
        self.assertAlmostEqual(self.made.line["s"][-1], self.made.catalog["length_m"], places=3)
        step = np.linalg.norm(np.diff(self.made.line["c"], axis=0), axis=1)
        self.assertLessEqual(step.max(), 0.51)

    def test_welds_are_at_every_elbow_end(self):
        c = self.made.catalog
        welds = [d["s_m"] for d in c["distractors"] if d["kind"] == "weld"]
        for section in c["sections"]:
            if section["kind"] == "elbow":
                for s in (section["s0_m"], section["s1_m"]):
                    self.assertLess(min(abs(s - w) for w in welds), 1e-4)
        self.assertLessEqual(max(np.diff([0.0] + sorted(welds) + [c["length_m"]])), 12.3)

    # ------------------------------------------------------------------------------ defects
    def test_defects_are_exposed_and_do_not_overlap(self):
        c = self.made.catalog
        boxes = [(d["id"], d["patch"], d["section_id"]) for d in c["defects"] + c["distractors"]
                 if "patch" in d]
        section = {s["id"]: s for s in c["sections"]}
        bands = [(d["s_m"] - 5e-4 * d["length_mm"], d["s_m"] + 5e-4 * d["length_mm"])
                 for d in c["distractors"] if d["kind"] == "joint"]
        for i, (name, a, home) in enumerate(boxes):
            self.assertEqual(section[home]["kind"], "straight", name)
            self.assertGreaterEqual(a["s0_m"], section[home]["s0_m"], name)
            self.assertLessEqual(a["s1_m"], section[home]["s1_m"], name)
            self.assertLessEqual(max(-a["theta0_deg"], a["theta1_deg"]), 120.001, name)
            for lo, hi in bands:
                self.assertFalse(a["s0_m"] < hi and lo < a["s1_m"], f"{name} touches a weld")
            for other, b, _ in boxes[i + 1:]:
                overlap = (a["s0_m"] < b["s1_m"] and b["s0_m"] < a["s1_m"]
                           and a["theta0_deg"] < b["theta1_deg"]
                           and b["theta0_deg"] < a["theta1_deg"])
                self.assertFalse(overlap, f"{name} overlaps {other}")

    def test_label_meshes_match_the_catalogue(self):
        """Position and area (3 %) of every label mesh, computed from the vector shape on disk."""
        g = self.made
        for d in g.catalog["defects"]:
            mesh = g.mesh(d["id"])
            self.assertEqual(objio.outward_fraction(mesh), 1.0, d["id"])
            s, theta, r = g.surface_coordinates(mesh.v)
            np.testing.assert_allclose(r, g.radius + pipeline.LABEL_OFFSET, atol=2.5e-5)
            arc = 1000.0 * g.radius
            if d["class"] == "crack":
                area, points = 0.0, []
                for line in d["shape"]["polylines"]:
                    p = np.array(line["points"]) * (1000.0, math.radians(arc))
                    w = np.array(line["widths_mm"])
                    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
                    area += float((step * 0.5 * (w[1:] + w[:-1])).sum())
                    points.append(p)
                points = np.vstack(points)
            else:
                area, points = 0.0, []
                for ring in d["shape"]["outlines"]:
                    p = np.array(ring["points"]) * (1000.0, math.radians(arc))
                    x, y = p[:, 0] - p[0, 0], p[:, 1] - p[0, 1]
                    size = 0.5 * abs(float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()))
                    area += -size if ring["hole"] else size
                    points.append(p)
                points = np.vstack(points)
            self.assertAlmostEqual(d["area_mm2"] / area, 1.0, delta=0.03, msg=d["id"])
            self.assertAlmostEqual(1e6 * mesh.area() / area, 1.0, delta=0.03, msg=d["id"])
            # 0.7 mm: rings are not exactly square to the chords of the curved axis
            slack = 0.7 + (0.6 * d["width_max_mm"] if d["class"] == "crack" else 0.0)
            self.assertLess(abs(1000 * s.min() - points[:, 0].min()), slack, d["id"])
            self.assertLess(abs(arc * theta.max() - points[:, 1].max()), slack, d["id"])

    def test_texel_rule(self):
        for d in self.made.catalog["defects"]:
            self.assertLessEqual(max(d["patch"].get("size_px", [0])), 1024, d["id"])
            if d["class"] == "crack":
                self.assertLessEqual(3 * d["texel_mm"], d["narrowest_line_mm"] + 2e-3,
                                     d["id"])

    def test_defect_entries(self):
        c = self.made.catalog
        items = c["defects"] + [d for d in c["distractors"] if d["kind"] == "stain"]
        self.assertEqual(len({d["asset_id"] for d in items}), len(items))
        self.assertEqual(len({d["seed"] for d in items}), len(items))
        self.assertEqual(len({d["texture"] for d in items}), len(items))
        for d in c["defects"]:
            self.assertTrue(d["visual_only"])
            self.assertTrue(d["id"].startswith(d["class"] + "_"))
            self.assertIn(d["patch"]["entity"], self.made.bodies)
            self.assertIn(d["id"], self.made.bodies)
        wanted = pipeline.load_preset(c["name"]) if c["name"] != "tiny" else tiny_preset()
        for cls in ("crack", "corrosion"):
            for subtype, count in wanted["defects"][cls].items():
                self.assertEqual(sum(d["class"] == cls and d["subtype"] == subtype
                                     for d in c["defects"]), count, subtype)

    # ------------------------------------------------------------------------------ seabed
    def test_burial_measured_on_the_written_tiles(self):
        g = self.made
        near = []
        for name in g.bodies:
            if name.startswith("seabed_") and name != "seabed_far":
                near.append(g.mesh(name))
        triangles = np.vstack([m.v[m.f] for m in near])
        for m in near:
            self.assertTrue((m.face_vectors()[:, 2] < 0).all(), "seabed must face up")
        surface = _Surface(g)
        stations = np.linspace(0.05, g.catalog["length_m"] - 0.05,
                               min(400, int(4 * g.catalog["length_m"])))
        fraction = seabed.measure_burial(triangles, surface, stations).fraction
        noted = g.catalog["burial"]["measured"]
        self.assertAlmostEqual(float(fraction.mean()), noted["mean"], delta=0.012)
        self.assertGreaterEqual(float(fraction.min()), noted["min"] - 0.02)
        self.assertLessEqual(float(fraction.max()), noted["max"] + 0.02)
        long = g.catalog["length_m"] > 25
        self.assertAlmostEqual(noted["mean"], 0.25, delta=0.03 if long else 0.06)
        stretches = g.catalog["burial"]["requested_stretches"]
        self.assertGreaterEqual(noted["share_between_15_and_35_percent"],
                                0.95 if stretches else 0.999)

    # ------------------------------------------------------------------------------ files
    def test_fragment(self):
        g, looks = self.made, {}
        for look in g.fragment.findall("looks/look"):
            self.assertNotIn(look.get("name"), looks)
            looks[look.get("name")] = look
        self.assertEqual(len(g.bodies), len(g.fragment.findall("static")), "names must be unique")
        used, triangles = set(), 0
        for name, body in g.bodies.items():
            self.assertIn(body.find("look").get("name"), looks, name)
            used.add(body.find("look").get("name"))
            self.assertIn(body.find("material").get("name"), MATERIALS)
            for part in ("physical", "visual"):
                node = body.find(part)
                if node is not None:
                    path = node.find("mesh").get("filename")
                    self.assertFalse(path.startswith("/") or ":" in path, path)
                    self.assertTrue(g.file(path).is_file(), path)
                    self.assertEqual([c.tag for c in node], ["mesh", "origin"])
            triangles += g.mesh(name).triangles
        self.assertEqual(used, set(looks), "every look is used")
        stats = g.catalog["statistics"]
        self.assertEqual(triangles, stats["triangles"])
        self.assertLessEqual(triangles, BUDGET[g.catalog["name"]])
        if stats["textures"]:
            for look in looks.values():
                for key in ("texture", "normal_map"):
                    data = g.file(look.get(key)).read_bytes()[:33]
                    self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
                    self.assertEqual(int.from_bytes(data[16:20], "big") % 4, 0, look.get(key))
                    self.assertEqual((data[24], data[25]), (8, 2), "8-bit RGB without alpha")

    def test_entity_names(self):
        known = ("pipe_section_", "pipe_elbow_", "pipe_weld_", "pipe_joint_", "pipe_patch_",
                 "crack_", "corrosion_", "stain_", "seabed_", "rock_", "plant_")
        for name in self.made.bodies:
            self.assertTrue(name.startswith(known), name)
            self.assertTrue(name == "seabed_far" or name.rsplit("_", 1)[1].isdigit(), name)

    def test_collision_meshes(self):
        """Pipe collision bodies are closed, wound outward and have few triangles."""
        for section in self.made.catalog["sections"][:12]:
            mesh = self.made.mesh(section["name"], "physical")
            self.assertLess(mesh.triangles, 600)
            self.assertEqual(len(objio.open_edges(mesh.f)), 0, section["name"])
            centre = mesh.v.mean(0)
            corner = mesh.v[mesh.f[:, 0]] - centre
            volume = np.einsum("ij,ij->i", corner, mesh.face_vectors()).sum() / 6
            exact = math.pi * self.made.radius ** 2 * section["length_m"]
            self.assertAlmostEqual(volume / exact, 1.0, delta=0.03, msg=section["name"])


class _Surface:
    """The part of PipeSurface that the burial measurement needs, read from centerline.csv."""

    def __init__(self, made):
        self.radius, self.frame = made.radius, made.frame


class TinyPipeline(OutputChecks, unittest.TestCase):
    """Complete run of the generator on a small preset."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        root = Path(cls.temporary.name)
        pipeline.generate(tiny_preset(), root / "assets/pipelines/tiny", root, workers=1)
        cls.made = Generated(root / "assets/pipelines/tiny", root)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_same_seed_gives_the_same_catalogue(self):
        with tempfile.TemporaryDirectory() as folder:
            root, texts = Path(folder), []
            for k, seed in enumerate((5, 5, 6)):
                out = root / f"assets/pipelines/run{k}"
                pipeline.generate(tiny_preset(seed), out, root, workers=1, textures=False)
                texts.append((out / "catalog.json").read_bytes())
            self.assertEqual(texts[0], texts[1])
            self.assertNotEqual(texts[0], texts[2])

    def test_folder_rules(self):
        """A folder is only emptied when this generator wrote it."""
        made = self.made
        self.assertTrue(pipeline.is_current(made.folder, tiny_preset()))
        self.assertFalse(pipeline.is_current(made.folder, tiny_preset(78)))
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "meshes").mkdir()
            (Path(folder) / "meshes/mine.obj").write_text("keep me")
            with self.assertRaises(pipeline.PresetError):
                pipeline.generate(tiny_preset(), folder, folder, workers=1, textures=False)
            self.assertTrue((Path(folder) / "meshes/mine.obj").is_file())

    def test_library(self):
        with tempfile.TemporaryDirectory() as folder:
            out = pipeline.generate_library("cracks", Path(folder) / "lib", count=1, workers=1)
            listed = json.loads((out / "library.json").read_text(encoding="utf-8"))
            self.assertTrue(listed["complete"])
            shapes = [n for n in listed["files"] if n.endswith(".json")]
            self.assertEqual(len(shapes), len(pipeline.defects.CRACK_SUBTYPES))
            for name in shapes:
                data = json.loads((out / "assets" / name).read_text(encoding="utf-8"))
                mask = pipeline.pipe_textures.load_png(out / "assets" / name.replace(
                    ".json", "_mask.png"))[..., 0]
                painted = mask.sum() / 255.0 * data["texel_mm"] ** 2
                self.assertAlmostEqual(painted / data["area_mm2"], 1.0, delta=0.12, msg=name)
            # it may replace its own files, but not a folder without its marker file
            pipeline.generate_library("seabed", out, count=1, workers=1)
            (out / "library.json").unlink()
            with self.assertRaises(pipeline.PresetError):
                pipeline.generate_library("seabed", out, count=1, workers=1)

    def test_wrong_presets_are_refused(self):
        with self.assertRaises(pipeline.PresetError):
            pipeline.load_preset("does_not_exist")
        endless = tiny_preset()
        endless["route"]["total_length_m"] = 3.0
        with self.assertRaises(pipeline.PresetError):
            pipeline.build_geometry(endless)
        crowded = tiny_preset()
        crowded["defects"].update(free_sections=0.8, corrosion={"general": 30})
        with self.assertRaises(pipeline.PresetError):
            pipeline.build_layout(crowded)


def _generated(name):
    """Return the folder of a preset and a decorator that skips the tests when it is not current."""
    folder = paths.simulation_root() / pipeline.PIPELINES / name
    ready = (not os.environ.get("AUV_SKIP_GENERATED")
             and pipeline.is_current(folder, pipeline.load_preset(name)))
    reason = (f"no current result in {folder}; run simulation/scripts/generate_pipeline.py "
              f"--preset {name}")
    return folder, unittest.skipUnless(ready, reason)


class DevelopmentPipeline(OutputChecks, unittest.TestCase):
    """The generated development pipeline, if it exists."""

    def test_specification(self):
        c = self.made.catalog
        self.assertAlmostEqual(c["length_m"], 30.0, delta=0.3)
        self.assertEqual(c["route"]["straights"], 3)
        self.assertEqual(len(c["route"]["elbows_deg"]), 2)
        self.assertEqual(len(c["defects"]), 14)
        self.assertEqual({d["subtype"] for d in c["defects"]},
                         set(pipeline.defects.CRACK_SUBTYPES + pipeline.defects.CORROSION_SUBTYPES))


class LongPipeline(OutputChecks, unittest.TestCase):
    """The generated 1 km pipeline, if it exists."""

    def test_specification(self):
        c = self.made.catalog
        route = c["route"]
        self.assertAlmostEqual(c["length_m"], 1000.0, delta=10.0)
        self.assertGreaterEqual(route["straights"], 20)
        self.assertGreaterEqual(len(route["elbows_deg"]), 19)
        self.assertTrue(all(10.0 <= abs(a) <= 60.0 for a in route["elbows_deg"]))
        self.assertGreaterEqual(route["min_self_distance_m"], 15.0)
        self.assertLessEqual(route["max_slope_deg"], 6.0)
        self.assertGreaterEqual(route["min_vertical_radius_m"], 40.0)
        self.assertAlmostEqual(len(c["defects"]), 160, delta=10)
        self.assertAlmostEqual(c["statistics"]["share_without_defect"], 0.5, delta=0.05)


for _case, _name in ((DevelopmentPipeline, "development"), (LongPipeline, "pipeline_1000m")):
    _folder, _condition = _generated(_name)

    def _load(cls, folder=_folder):
        cls.made = Generated(folder, paths.simulation_root())

    _case.setUpClass = classmethod(_load)
    globals()[_case.__name__] = _condition(_case)
del _case  # unittest would find the last class a second time under this name


if __name__ == "__main__":
    unittest.main()
