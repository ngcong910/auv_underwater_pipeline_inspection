"""Tests of the image conversion, the new size and the lens correction."""

import array
import math
from types import SimpleNamespace
import unittest

from auv_perception.image_preprocessing import (
    encode_picture, image_from_message, image_to_message, ImageFormatError, ImagePreprocessor,
    make_undistort, PreprocessingParameters)
from auv_perception.interfaces import CameraModel
import cv2
import numpy as np


class ImageMessage(SimpleNamespace):
    """Plain object with the fields of a sensor_msgs/Image."""

    def __init__(self, **fields):
        """Fill the fields that are not given with the ROS defaults."""
        values = {'header': SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=0), frame_id=''),
                  'height': 0, 'width': 0, 'encoding': '', 'is_bigendian': 0, 'step': 0,
                  'data': array.array('B')}
        values.update(fields)
        super().__init__(**values)


def picture(width=12, height=8):
    """Return an RGB picture in which every pixel and channel has its own value."""
    values = np.arange(width * height * 3, dtype=np.uint32) % 251
    return values.astype(np.uint8).reshape(height, width, 3)


def message(rgb, encoding='rgb8', padding=0):
    """Build an image message with this encoding and with unused bytes at the end of the rows."""
    channels = {'rgb8': rgb, 'bgr8': rgb[:, :, ::-1], 'mono8': rgb[:, :, :1],
                'rgba8': np.dstack([rgb, np.full(rgb.shape[:2], 9, np.uint8)]),
                'bgra8': np.dstack([rgb[:, :, ::-1], np.full(rgb.shape[:2], 9, np.uint8)])}
    pixels = channels[encoding].reshape(rgb.shape[0], -1)
    rows = np.hstack([pixels, np.full((rgb.shape[0], padding), 77, np.uint8)])
    return ImageMessage(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=7, nanosec=500000000), frame_id='cam'),
        height=rgb.shape[0], width=rgb.shape[1], encoding=encoding, step=rows.shape[1],
        data=array.array('B', rows.tobytes()))


def camera(width=1200, height=800, **changes):
    """Return the simulated camera: 90 deg horizontal field of view."""
    values = {'width': width, 'height': height, 'fx': width / 2, 'fy': width / 2,
              'cx': width / 2, 'cy': height / 2}
    values.update(changes)
    return CameraModel(**values)


class TestConversion(unittest.TestCase):
    """sensor_msgs/Image <-> array."""

    def test_colour_encodings(self):
        rgb = picture()
        for encoding in ('rgb8', 'bgr8', 'rgba8', 'bgra8'):
            for padding in (0, 5):
                with self.subTest(encoding=encoding, padding=padding):
                    result = image_from_message(message(rgb, encoding, padding))
                    np.testing.assert_array_equal(result, rgb)
                    self.assertTrue(result.flags.writeable, 'own copy, not the message')

    def test_grey_image_becomes_three_equal_channels(self):
        rgb = picture()
        result = image_from_message(message(rgb, 'mono8'))
        for channel in range(3):
            np.testing.assert_array_equal(result[:, :, channel], rgb[:, :, 0])

    def test_data_as_bytes_or_array(self):
        rgb = picture()
        for kind in (bytes, bytearray, lambda data: np.frombuffer(bytes(data), np.uint8)):
            source = message(rgb)
            source.data = kind(source.data)
            np.testing.assert_array_equal(image_from_message(source), rgb)

    def test_messages_that_cannot_be_read(self):
        good = {'height': 2, 'width': 2, 'encoding': 'rgb8', 'step': 6,
                'data': array.array('B', bytes(12))}
        image_from_message(ImageMessage(**good))
        for changes, text in (({'encoding': '32FC1'}, 'not supported'),
                              ({'height': 3}, 'do not fit'), ({'step': 5}, 'do not fit'),
                              ({'width': 0}, 'do not fit'), ({'height': 0}, 'do not fit')):
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(ImageFormatError, text):
                    image_from_message(ImageMessage(**{**good, **changes}))

    def test_round_trip_keeps_pixels_and_header(self):
        rgb = picture()
        source = message(rgb, 'bgr8', padding=3)
        result = image_to_message(image_from_message(source), 'rgb8', source.header, ImageMessage)
        self.assertEqual((result.width, result.height, result.step, result.encoding),
                         (12, 8, 36, 'rgb8'))
        self.assertEqual((result.header.stamp.sec, result.header.frame_id), (7, 'cam'))
        self.assertIsInstance(result.data, array.array)
        np.testing.assert_array_equal(image_from_message(result), rgb)

    def test_mask_message(self):
        mask = np.zeros((4, 6), np.uint8)
        mask[1, 2] = 255
        result = image_to_message(mask, 'mono8', message(picture()).header, ImageMessage)
        self.assertEqual((result.width, result.height, result.step), (6, 4, 6))
        self.assertEqual(result.data[1 * 6 + 2], 255)

    def test_wrong_arrays_are_refused(self):
        header = message(picture()).header
        for wrong, encoding in ((np.zeros((4, 6)), 'mono8'), (np.zeros((4, 6, 3)), 'rgb8'),
                                (np.zeros((4, 6), np.uint8), 'rgb8'),
                                (np.zeros((4, 6, 4), np.uint8), 'rgb8'),
                                (np.zeros((4, 6, 3), np.uint8), 'mono8')):
            with self.subTest(shape=wrong.shape), self.assertRaises(ImageFormatError):
                image_to_message(wrong, encoding, header, ImageMessage)

    def test_preview_files(self):
        rgb = np.zeros((16, 24, 3), np.uint8)
        rgb[:, :, 0] = 200  # red
        for ending, tolerance in (('png', 0), ('jpg', 12)):
            data = np.frombuffer(encode_picture(rgb, ending), np.uint8)
            back = cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            self.assertLessEqual(int(np.abs(back.astype(int) - rgb).max()), tolerance, ending)


class TestCameraModel(unittest.TestCase):
    """Intrinsics from camera_info and for a new size."""

    def info(self, **changes):
        values = {'width': 1200, 'height': 800, 'distortion_model': 'plumb_bob',
                  'd': array.array('d', [0.0] * 5),
                  'k': np.array([600.0, 0.0, 600.0, 0.0, 600.0, 400.0, 0.0, 0.0, 1.0])}
        values.update(changes)
        return SimpleNamespace(**values)

    def test_camera_of_the_simulator(self):
        model = CameraModel.from_camera_info(self.info())
        self.assertEqual((model.fx, model.fy, model.cx, model.cy), (600.0, 600.0, 600.0, 400.0))
        self.assertFalse(model.is_distorted)
        self.assertAlmostEqual(math.degrees(2 * math.atan(model.width / 2 / model.fx)), 90.0)

    def test_uncalibrated_camera_is_refused(self):
        for changes in ({'k': np.zeros(9)}, {'width': 0}, {'k': np.full(9, math.nan)}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                CameraModel.from_camera_info(self.info(**changes))

    def test_new_size_keeps_the_view_angles(self):
        small = camera().scaled(600, 400)
        self.assertEqual((small.width, small.height), (600, 400))
        self.assertAlmostEqual(small.fx, 300.0)
        self.assertAlmostEqual(small.cy, 200.0)
        squeezed = camera().scaled(600, 800)
        self.assertAlmostEqual(squeezed.fx, 300.0)
        self.assertAlmostEqual(squeezed.fy, 600.0)


class TestPreprocessor(unittest.TestCase):
    """The complete step from message to picture."""

    def test_half_size_is_the_mean_of_four_pixels(self):
        rgb = picture(12, 8)
        preprocessor = ImagePreprocessor(PreprocessingParameters(output_width=6))
        preprocessor.set_camera(camera(12, 8))
        frame = preprocessor.process(message(rgb))
        self.assertAlmostEqual(frame.stamp, 7.5)
        self.assertEqual(frame.image.shape, (4, 6, 3))
        mean = rgb.astype(float).reshape(4, 2, 6, 2, 3).mean(axis=(1, 3))
        self.assertLessEqual(float(np.abs(frame.image - mean).max()), 1.0)
        self.assertEqual((frame.camera.width, frame.camera.height), (6, 4))
        self.assertAlmostEqual(frame.camera.fx, 3.0)

    def test_original_size(self):
        rgb = picture()
        frame = ImagePreprocessor(PreprocessingParameters(output_width=0)).process(message(rgb))
        np.testing.assert_array_equal(frame.image, rgb)
        self.assertIsNone(frame.camera)
        with self.assertRaises(ValueError):
            frame.image[0, 0, 0] = 1  # shared by all modules

    def test_size_rules(self):
        def size(width, height):
            parameters = PreprocessingParameters(output_width=width, output_height=height)
            return ImagePreprocessor(parameters).output_size(1200, 800)

        self.assertEqual(size(600, 0), (600, 400))
        self.assertEqual(size(640, 480), (640, 480))
        self.assertEqual(size(0, 0), (1200, 800))
        for wrong in ({'output_width': -1}, {'output_width': 0, 'output_height': 400}):
            with self.assertRaises(ValueError):
                PreprocessingParameters(**wrong)

    def test_camera_info_of_another_size_is_not_used(self):
        preprocessor = ImagePreprocessor(PreprocessingParameters(output_width=0))
        preprocessor.set_camera(camera(1200, 800))
        self.assertIsNone(preprocessor.process(message(picture())).camera)

    def test_no_enhancement(self):
        """A constant picture stays exactly as it is."""
        rgb = np.full((800, 1200, 3), (10, 60, 90), np.uint8)
        frame = ImagePreprocessor(PreprocessingParameters()).process(message(rgb))
        self.assertTrue(np.all(frame.image == (10, 60, 90)))


class TestUndistort(unittest.TestCase):
    """Removal of the lens distortion."""

    distorted = camera(120, 80, distortion_model='plumb_bob',
                       distortion=(-0.25, 0.08, 0.0, 0.0, 0.0))

    def test_camera_without_distortion_changes_nothing(self):
        rgb = picture(120, 80)
        ideal = camera(120, 80, distortion_model='plumb_bob', distortion=(0.0,) * 5)
        np.testing.assert_array_equal(make_undistort(ideal)(rgb), rgb)

    def test_dot_moves_to_its_ideal_place(self):
        """A dot is drawn where the lens images it and must end up where a pinhole would."""
        matrix = np.array([[60.0, 0.0, 60.0], [0.0, 60.0, 40.0], [0.0, 0.0, 1.0]])
        ideal = np.array([[100.0, 60.0]])
        rays = np.array([[(100.0 - 60.0) / 60.0, (60.0 - 40.0) / 60.0, 1.0]])
        seen, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), matrix,
                                    np.array(self.distorted.distortion))
        rows, columns = np.mgrid[0:80, 0:120]
        blob = np.exp(-((columns - seen[0, 0, 0]) ** 2 + (rows - seen[0, 0, 1]) ** 2) / 8.0)
        source = np.repeat((255 * blob).astype(np.uint8)[:, :, None], 3, axis=2)
        result = make_undistort(self.distorted)(source)[:, :, 0].astype(float)
        weight = result.sum()
        found = np.array([(result * columns).sum(), (result * rows).sum()]) / weight
        self.assertGreater(float(np.linalg.norm(seen[0, 0] - ideal[0])), 2.0)
        np.testing.assert_allclose(found, ideal[0], atol=0.6)

    def test_switch(self):
        rgb = picture(120, 80)
        for wanted in (False, True):
            preprocessor = ImagePreprocessor(
                PreprocessingParameters(output_width=0, undistort=wanted))
            preprocessor.set_camera(self.distorted)
            frame = preprocessor.process(message(rgb))
            self.assertEqual(np.array_equal(frame.image, rgb), not wanted)
            self.assertEqual(frame.camera.is_distorted, not wanted)

    def test_own_function(self):
        preprocessor = ImagePreprocessor(PreprocessingParameters(output_width=0),
                                         undistort=lambda source: 255 - source)
        rgb = picture()
        np.testing.assert_array_equal(preprocessor.process(message(rgb)).image, 255 - rgb)

    def test_unknown_model(self):
        with self.assertRaisesRegex(ValueError, 'equidistant'):
            make_undistort(camera(120, 80, distortion_model='equidistant',
                                  distortion=(0.1, 0.0, 0.0, 0.0)))


if __name__ == '__main__':
    unittest.main()
