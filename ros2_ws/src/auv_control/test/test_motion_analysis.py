"""Tests of the judgement used by the thruster test tool, with invented motion."""

import math
import unittest

from auv_control.motion_analysis import (analyse, describe, expected_axes, Motion, rotation_matrix,
                                         rotation_vector, table, wrong_axes, wrong_thrusters)
import numpy as np


def turn(axis, angle):
    """Return the quaternion x, y, z, w of a rotation about one body axis."""
    values = [0.0, 0.0, 0.0, math.cos(angle / 2)]
    values[axis] = math.sin(angle / 2)
    return tuple(values)


def pulse(acceleration=(0.0, 0.0, 0.0), axis=2, angle=lambda t: 0.0, start=(0.0, 0.0, 0.0),
          heading=0.0, yaw_rate=lambda t: 0.0):
    """Return two seconds of motion with a constant acceleration and a given rotation."""
    matrix = rotation_matrix(turn(2, heading))
    samples = []
    for time in np.arange(0.0, 2.01, 0.02):
        speed = np.array(start) + np.array(acceleration) * time
        moved = np.array(start) * time + np.array(acceleration) * time ** 2 / 2
        rotation = turn(axis, angle(time)) if heading == 0.0 else turn(2, heading)
        samples.append(Motion(float(time), tuple((matrix @ moved + [0, 0, 5]).tolist()), rotation,
                              tuple(speed.tolist()), (0.0, 0.0, yaw_rate(time))))
    return samples


class TestRotation(unittest.TestCase):
    """Rotation matrix and vector."""

    def test_vector(self):
        """Axis and angle come back."""
        for axis in range(3):
            for angle in (0.0, 1e-7, 0.5, -1.2, 3.0):
                vector = rotation_vector(rotation_matrix(turn(axis, angle)))
                expected = np.zeros(3)
                expected[axis] = angle
                np.testing.assert_allclose(vector, expected, atol=1e-9)


class TestAnalyse(unittest.TestCase):
    """Response of the vehicle."""

    def test_translation_in_body_axes(self):
        """With heading 90 deg a surge motion goes east but is reported as surge."""
        response = analyse(pulse((0.1, 0.0, 0.0), heading=math.pi / 2))
        np.testing.assert_allclose(response.effect[:3], [0.2, 0.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(response.displacement, [0.2, 0.0, 0.0], atol=1e-9)
        self.assertAlmostEqual(response.window, 2.0)
        self.assertAlmostEqual(response.depth, 5.0)

    def test_drift_is_subtracted(self):
        """A vehicle that already rises does not look like an upward thrust."""
        response = analyse(pulse((0.0, 0.0, 0.05), start=(0.0, 0.0, -0.13)))
        self.assertAlmostEqual(response.effect[2], 0.1)
        self.assertAlmostEqual(response.displacement[2], 0.1)

    def test_swinging_roll(self):
        """Roll that swings back still shows the direction of the moment."""
        response = analyse(pulse(axis=0, angle=lambda t: 0.1 * (1.0 - math.cos(math.pi * t))))
        self.assertAlmostEqual(response.effect[3], math.degrees(0.1), places=1)

    def test_yaw_against_an_old_turn(self):
        """A moment to the left is seen although the vehicle still turns to the right."""
        response = analyse(pulse(angle=lambda t: 0.03 * t, yaw_rate=lambda t: 0.03 - 0.01 * t))
        self.assertAlmostEqual(response.effect[5], math.degrees(-0.02))

    def test_window_ends_with_a_large_turn(self):
        """After 30 deg the axes are mixed, so the rest of the pulse is ignored."""
        response = analyse(pulse(axis=2, angle=lambda t: 0.5 * t))
        self.assertLess(response.window, 1.1)

    def test_too_few_samples(self):
        """One sample is no motion."""
        with self.assertRaises(ValueError):
            analyse(pulse()[:1])


class TestJudgement(unittest.TestCase):
    """Comparison with the expected direction."""

    def test_expected_axes(self):
        """Forces and moments are compared separately; small ones are ignored."""
        self.assertEqual(expected_axes([0.7, -0.7, 0.0, 0.003, 0.02, 0.28]),
                         {0: 1.0, 1: -1.0, 5: 1.0})
        self.assertEqual(expected_axes([0.0, 0.0, 0.0, 0.0, -0.8, 0.0]), {4: -1.0})

    def test_wrong_axes(self):
        """A wrong sign and a missing motion are both found."""
        response = analyse(pulse((0.1, 0.0, -0.1)))
        self.assertEqual(wrong_axes(response, {0: 1.0}), [])
        self.assertEqual(wrong_axes(response, {0: 1.0, 1: 1.0, 2: 1.0}), ['sway', 'heave'])

    def test_wrong_thrusters(self):
        """Missing, reversed and unwanted thrust is found, the loss by motion is accepted."""
        self.assertEqual(wrong_thrusters([0.9, 0.0, -2.0], [1.03, 0.0, -2.5]), [])
        self.assertEqual(wrong_thrusters([0.0, 1.0, 2.0, 0.0], [1.03, 0.0, -2.0, 0.0]), [0, 1, 2])

    def test_text(self):
        """Table and description are readable."""
        self.assertEqual(describe([0.1234, 0, 0, 0, 0, -5.0], [0, 5]),
                         'surge +0.12 m/s, yaw -5.00 deg/s')
        self.assertEqual(table([['a', 'bb'], ['ccc', 'd']]), 'a    bb\n-------\nccc  d')


if __name__ == '__main__':
    unittest.main()
