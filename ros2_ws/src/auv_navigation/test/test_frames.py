"""Tests of the rotation functions."""

import math
import random
import unittest

from auv_navigation import frames
import numpy as np


def axis_rotation(axis: int, angle: float) -> np.ndarray:
    """Return the matrix of a right-handed rotation about one axis, written down independently."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array({
        0: [[1, 0, 0], [0, c, -s], [0, s, c]],
        1: [[c, 0, s], [0, 1, 0], [-s, 0, c]],
        2: [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis], dtype=float)


class TestFrames(unittest.TestCase):
    """Conventions of the project: NED, FRD, R = Rz(yaw) * Ry(pitch) * Rx(roll)."""

    def setUp(self):
        generator = random.Random(1)
        self.angles = [(generator.uniform(-3.1, 3.1), generator.uniform(-1.5, 1.5),
                        generator.uniform(-3.1, 3.1)) for _ in range(50)]

    def test_matrix_is_the_product_of_the_three_rotations(self):
        for roll, pitch, yaw in self.angles:
            expected = axis_rotation(2, yaw) @ axis_rotation(1, pitch) @ axis_rotation(0, roll)
            np.testing.assert_allclose(frames.rpy_to_matrix(roll, pitch, yaw), expected,
                                       atol=1e-12)

    def test_quaternion_and_matrix_agree(self):
        for angles in self.angles:
            np.testing.assert_allclose(
                frames.quaternion_to_matrix(frames.rpy_to_quaternion(*angles)),
                frames.rpy_to_matrix(*angles), atol=1e-12)

    def test_angles_survive_the_round_trip(self):
        for angles in self.angles:
            quaternion = frames.rpy_to_quaternion(*angles)
            np.testing.assert_allclose(frames.quaternion_to_rpy(quaternion), angles, atol=1e-9)
            np.testing.assert_allclose(frames.quaternion_to_rpy(-quaternion), angles, atol=1e-9)

    def test_product_and_inverse(self):
        for first, second in zip(self.angles, self.angles[1:]):
            a, b = frames.rpy_to_quaternion(*first), frames.rpy_to_quaternion(*second)
            np.testing.assert_allclose(
                frames.quaternion_to_matrix(frames.quaternion_multiply(a, b)),
                frames.quaternion_to_matrix(a) @ frames.quaternion_to_matrix(b), atol=1e-12)
            np.testing.assert_allclose(
                frames.quaternion_multiply(a, frames.quaternion_inverse(a)), [0, 0, 0, 1],
                atol=1e-12)

    def test_signs(self):
        # yaw +90 deg: the nose points east; pitch +: nose up (-z); roll +: right side down (+z)
        np.testing.assert_allclose(
            frames.rpy_to_matrix(0, 0, math.pi / 2) @ [1, 0, 0], [0, 1, 0], atol=1e-12)
        self.assertLess((frames.rpy_to_matrix(0, 0.1, 0) @ [1, 0, 0])[2], 0.0)
        self.assertGreater((frames.rpy_to_matrix(0.1, 0, 0) @ [0, 1, 0])[2], 0.0)

    def test_wrap_angle(self):
        self.assertAlmostEqual(frames.wrap_angle(math.radians(270.0)), -math.pi / 2)
        self.assertAlmostEqual(frames.wrap_angle(math.radians(-190.0)), math.radians(170.0))
        self.assertEqual(frames.wrap_angle(math.pi), math.pi)
        self.assertEqual(frames.wrap_angle(-math.pi), math.pi)
        self.assertEqual(frames.wrap_angle(0.0), 0.0)


if __name__ == '__main__':
    unittest.main()
