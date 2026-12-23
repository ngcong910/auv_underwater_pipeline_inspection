"""
Test templates for the modules the student writes.

All classes are skipped.  When a module is written: remove its `@unittest.skip` line and add your
own tests, best with real images of the simulator and with their label masks.  The checks describe
what every correct implementation does; they do not say how.
"""

import unittest

from auv_perception.classical_vision import (
    ClassicalPipelineDetector, ClassicalVisionParameters)
from auv_perception.defect_processing import DefectProcessingParameters, DefectProcessor
from auv_perception.interfaces import (
    CameraFrame, CameraModel, InferenceResult, PIPELINE_PIXEL, PipelineMask)
from auv_perception.pipeline_geometry import PipelineGeometry, PipelineGeometryParameters
import numpy as np

WIDTH, HEIGHT = 600, 400
CAMERA = CameraModel(WIDTH, HEIGHT, 300.0, 300.0, 300.0, 200.0)
CLASSES = ('crack', 'corrosion')


def frame(picture=None):
    """Return a camera frame, by default a plain sea-green picture."""
    if picture is None:
        picture = np.full((HEIGHT, WIDTH, 3), (20, 70, 80), np.uint8)
    return CameraFrame(1.0, picture, CAMERA)


def band(left, right):
    """Return the mask of a pipeline that runs straight through the picture from bottom to top."""
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    mask[:, left:right] = PIPELINE_PIXEL
    return PipelineMask(mask, 0.9)


@unittest.skip('TODO(student): remove this line when ClassicalPipelineDetector is written')
class TestClassicalPipelineDetector(unittest.TestCase):
    """Properties of the classical detector."""

    def setUp(self):
        self.detector = ClassicalPipelineDetector(ClassicalVisionParameters())

    def test_empty_water(self):
        """No pipeline in the picture means no answer."""
        self.assertIsNone(self.detector.detect(frame()))
        noise = np.random.default_rng(1).normal(60.0, 6.0, (HEIGHT, WIDTH, 3))
        self.assertIsNone(self.detector.detect(frame(noise.clip(0, 255).astype(np.uint8))))

    def test_format_of_the_mask(self):
        """The mask has the size of the picture and only the values 0 and 255."""
        self.fail('write this test with a camera image that shows the pipeline')

    def test_quality(self):
        """Compare with the label mask of the simulator and measure how much they overlap."""
        self.fail('write this test with several images, also turbid and dark ones')

    def test_time(self):
        """Measure how long one image takes; a new one arrives every 100 ms."""
        self.fail('write this test on the computer that runs the vehicle')


@unittest.skip('TODO(student): remove this line when PipelineGeometry is written')
class TestPipelineGeometry(unittest.TestCase):
    """Properties of centre line and pose."""

    def setUp(self):
        self.geometry = PipelineGeometry(PipelineGeometryParameters())

    def test_centerline_of_a_straight_band(self):
        """The line runs through the middle of the band, from the lower to the upper border."""
        line = self.geometry.centerline(band(200, 300), frame())
        line.check()
        np.testing.assert_allclose(line.points[:, 0], 250.0 / WIDTH, atol=0.01)
        self.assertGreater(line.points[0, 1], line.points[-1, 1])

    def test_pipeline_in_the_middle(self):
        """A pipeline straight ahead lies in front of the vehicle, below it and not to a side."""
        mask = band(220, 380)
        line = self.geometry.centerline(mask, frame())
        pose = self.geometry.pose(mask, line, frame())
        pose.check()
        self.assertAlmostEqual(pose.position[1], 0.0, delta=0.05)
        self.assertGreater(pose.position[2], 0.0)

    def test_side(self):
        """A pipeline in the right half of the picture lies to the right (y > 0)."""
        mask = band(400, 500)
        pose = self.geometry.pose(mask, self.geometry.centerline(mask, frame()), frame())
        self.assertGreater(pose.position[1], 0.0)

    def test_mask_without_a_usable_line(self):
        """A few scattered pixels give no answer."""
        mask = np.zeros((HEIGHT, WIDTH), np.uint8)
        mask[::50, ::50] = PIPELINE_PIXEL
        self.assertIsNone(self.geometry.centerline(PipelineMask(mask, 0.1), frame()))

    def test_accuracy(self):
        """Compare with the true pose for many recorded poses of the vehicle."""
        self.fail('write this test with images and poses from the simulator')


@unittest.skip('TODO(student): remove this line when DefectProcessor is written')
class TestDefectProcessor(unittest.TestCase):
    """Properties of the defect list."""

    def setUp(self):
        self.parameters = DefectProcessingParameters(min_score=0.5)
        self.processor = DefectProcessor(self.parameters)

    def boxes(self, *rows):
        """Return a model output with (x_min, y_min, x_max, y_max, score, class) per box."""
        table = np.array(rows, dtype=float).reshape(-1, 6)
        return InferenceResult(boxes=table[:, :4], scores=table[:, 4],
                               class_ids=table[:, 5].astype(int))

    def process(self, result):
        """Run a fresh image through the processor."""
        found = self.processor.process(result, CLASSES, band(200, 400), frame())
        found.check()
        return found.defects

    def test_nothing_found(self):
        """No box gives an empty list, not None."""
        self.assertEqual(self.process(self.boxes()), ())

    def test_one_clear_defect(self):
        """Class name, score and place are passed on."""
        defects = self.process(self.boxes((250, 100, 290, 110, 0.9, 1)))
        self.assertEqual(len(defects), 1)
        self.assertEqual(defects[0].class_name, 'corrosion')
        self.assertAlmostEqual(defects[0].center_x, 270.0)
        self.assertAlmostEqual(defects[0].height, 10.0)

    def test_weak_finding(self):
        """A score below the limit is not reported."""
        self.assertEqual(self.process(self.boxes((250, 100, 290, 110, 0.2, 0))), ())

    def test_same_defect_twice(self):
        """Decide what happens to two boxes that nearly cover each other."""
        self.fail('write this test for your design')

    def test_following_images(self):
        """Decide how the same defect is recognised again in the next image."""
        self.fail('write this test for your design')


@unittest.skip('TODO(student): remove this line when InferenceBackend is written')
class TestInferenceBackend(unittest.TestCase):
    """Properties of the backend."""

    def test_same_result_as_in_training(self):
        """Save input and output of one image in the training notebook and compare them here."""
        self.fail('write this test with your exported model')

    def test_missing_device(self):
        """A device that does not exist gives an exception with a clear text."""
        self.fail('write this test for your library')


if __name__ == '__main__':
    unittest.main()
