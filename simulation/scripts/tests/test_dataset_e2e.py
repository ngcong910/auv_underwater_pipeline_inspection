"""End-to-end test with the real simulator: six samples on the pipeline `development`.

Needs a graphics card, the generated pipeline and the built capture tool, so it only runs when it is
asked for:

    AUV_SIM_TOOL=simulation/scripts/sim_tool/build/auv_sim_tool \
        python3 -m unittest tests.test_dataset_e2e -v          (in simulation/scripts)

AUV_SIM_RUNNER is an optional command in front of the tool (for example a memory guard), and
AUV_E2E_DIR keeps the dataset in a folder of your choice so that you can look at it.
"""

import contextlib
import io
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import capture_pairs  # noqa: E402
import split_dataset  # noqa: E402
import validate_dataset  # noqa: E402
from auvsim import dataset_checks, paths  # noqa: E402
from auvsim import dataset_common as common  # noqa: E402

TOOL = os.environ.get("AUV_SIM_TOOL", "")
CATALOG = paths.simulation_root() / "assets" / "pipelines" / "development" / "catalog.json"


def call(function, *args):
    """Call a command line tool; returns (exit code, text)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = common.run_cli(lambda: function([str(a) for a in args]))
    return code, out.getvalue()


@unittest.skipUnless(TOOL and Path(TOOL).is_file(), "set AUV_SIM_TOOL to the capture tool to run this test")
@unittest.skipUnless(CATALOG.is_file(), "generate the pipeline 'development' first")
class EndToEndTest(unittest.TestCase):
    """plan -> capture -> labels -> split -> validate on the real simulator."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        root = Path(os.environ.get("AUV_E2E_DIR") or cls.temporary.name)
        cls.layout = common.Layout(root / "dataset_e2e")
        cls.code, cls.text = call(capture_pairs.main, "--scenario", "development", "--samples", 6, "--seed", 3,
                                  "--dataset-dir", cls.layout.root, "--tool", TOOL,
                                  "--runner", os.environ.get("AUV_SIM_RUNNER", ""))

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_1_capture(self):
        self.assertEqual(self.code, 0, self.text)
        self.assertEqual(len(self.layout.samples()), 6)
        self.assertTrue(all(self.layout.is_finished(s) for s in self.layout.samples()))

    def test_2_split_and_validation(self):
        code, text = call(split_dataset.main, "--dataset-dir", self.layout.root)
        self.assertEqual(code, 0, text)
        code, text = call(validate_dataset.main, "--dataset-dir", self.layout.root)
        self.assertEqual(code, 0, text)

    def test_3_labels_lie_on_the_defects(self):
        """In the reference picture a well visible defect differs from the coating next to it."""
        seen = 0
        for sample in self.layout.samples():
            metadata = common.read_json(self.layout.metadata(sample))
            self.assertLess(metadata["checks"]["pipe_radius_error_mm"] or 0.0, 2.0)
            for defect in metadata["defects"]:
                if defect["visible_pixels"] >= 60 and defect["mean_width_px"] >= 1.0:
                    seen += 1
                    self.assertGreater(defect["contrast"]["reference"]["delta_e"], 3.0, defect["id"])
        self.assertGreater(seen, 0)

    def test_4_pairs_are_aligned(self):
        measured = 0
        for sample in self.layout.samples():
            mask = common.read_png(self.layout.mask(sample, "pipeline")) > 0
            dx, dy, peak = dataset_checks.pair_shift(common.read_png(self.layout.reference(sample)),
                                                     common.read_png(self.layout.degraded(sample)), mask)
            if peak >= dataset_checks.MIN_PEAK:
                measured += 1
                self.assertLess(math.hypot(dx, dy), dataset_checks.MAX_SHIFT_PX, sample)
        self.assertGreater(measured, 0)

    def test_5_water_changes_the_picture_and_nothing_else(self):
        for sample in self.layout.samples():
            reference, degraded = (common.read_png(getattr(self.layout, kind)(sample)).astype(float)
                                   for kind in ("reference", "degraded"))
            self.assertGreater(float(np.abs(reference - degraded).mean()), 2.0)
            record = common.read_json(self.layout.record(sample))
            first, second = (record["views"][kind] for kind in ("reference", "degraded"))
            self.assertEqual(first["camera_position_ned_m"], second["camera_position_ned_m"])
            self.assertEqual(first["camera_rotation"], second["camera_rotation"])


if __name__ == "__main__":
    unittest.main()
