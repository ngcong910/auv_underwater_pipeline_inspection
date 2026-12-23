"""Tests of the feedback given to the controllers."""

import math
import unittest

from auv_control.vehicle_state import quaternion_to_euler, StateTracker

TIMEOUTS = {'imu': 0.1, 'pressure': 0.3, 'dvl': 0.5, 'altitude': 0.5, 'navigation': 0.3}


def euler_to_quaternion(roll, pitch, yaw):
    """Return x, y, z, w of Rz(yaw) * Ry(pitch) * Rx(roll), as product of three quaternions."""
    def multiply(a, b):
        """Return the product a * b."""
        ax, ay, az, aw = a
        bx, by, bz, bw = b
        return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)
    turn_z = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
    turn_y = (0.0, math.sin(pitch / 2), 0.0, math.cos(pitch / 2))
    turn_x = (math.sin(roll / 2), 0.0, 0.0, math.cos(roll / 2))
    return multiply(multiply(turn_z, turn_y), turn_x)


class TestQuaternion(unittest.TestCase):
    """Conversion to roll, pitch, yaw."""

    def test_round_trip(self):
        """Angles survive the conversion."""
        for angles in ((0.3, -0.2, 1.0), (-1.0, 0.5, -3.0), (0.0, 0.0, 3.1), (3.0, 1.2, 0.0)):
            result = quaternion_to_euler(*euler_to_quaternion(*angles))
            for value, expected in zip(result, angles):
                self.assertAlmostEqual(value, expected)

    def test_broken_quaternion(self):
        """An empty or infinite quaternion gives NaN instead of an exception."""
        for values in ((0.0, 0.0, 0.0, 0.0), (math.nan, 0.0, 0.0, 1.0), (math.inf, 0, 0, 0)):
            self.assertTrue(all(math.isnan(value) for value in quaternion_to_euler(*values)))


class TestStateTracker(unittest.TestCase):
    """Freshness and validity."""

    def test_nothing_received(self):
        """All values are NaN and marked invalid."""
        state = StateTracker('sensors', TIMEOUTS).state(0.0)
        self.assertFalse(state.attitude_valid or state.depth_valid or state.velocity_valid)
        self.assertTrue(math.isnan(state.roll) and math.isnan(state.depth) and math.isnan(state.u))

    def test_sensors(self):
        """Each sensor fills its own part and expires on its own."""
        tracker = StateTracker('sensors', TIMEOUTS)
        tracker.set_imu((0.1, 0.2, 0.3), (0.4, 0.5, 0.6), 0.0)
        tracker.set_depth(7.0, 0.0)
        tracker.set_dvl((1.0, 2.0, 3.0), True, 0.0)
        state = tracker.state(0.05)
        self.assertEqual((state.roll, state.pitch, state.yaw), (0.1, 0.2, 0.3))
        self.assertEqual((state.p, state.q, state.r), (0.4, 0.5, 0.6))
        self.assertEqual(state.depth, 7.0)
        self.assertEqual((state.u, state.v, state.w), (1.0, 2.0, 3.0))
        self.assertTrue(state.attitude_valid and state.depth_valid and state.velocity_valid)
        state = tracker.state(0.2)
        self.assertFalse(state.attitude_valid)
        self.assertTrue(math.isnan(state.yaw))
        self.assertTrue(state.depth_valid)

    def test_dvl_without_bottom_lock(self):
        """The velocity 0 + noise of a DVL without bottom lock is not passed on."""
        tracker = StateTracker('sensors', TIMEOUTS)
        tracker.set_dvl((0.001, 0.0, 0.0), False, 0.0)
        state = tracker.state(0.0)
        self.assertFalse(state.velocity_valid)
        self.assertTrue(math.isnan(state.u))

    def test_altitude(self):
        """The altimeter is used with both sources; -1 means that the bottom is not seen."""
        for source in ('sensors', 'navigation'):
            tracker = StateTracker(source, TIMEOUTS)
            tracker.set_altitude(2.5, 0.0)
            self.assertEqual((tracker.state(0.1).altitude, tracker.state(0.1).altitude_valid),
                             (2.5, True))
            self.assertFalse(tracker.state(0.6).altitude_valid)
            tracker.set_altitude(-1.0, 1.0)
            self.assertFalse(tracker.state(1.0).altitude_valid)
            self.assertTrue(math.isnan(tracker.state(1.0).altitude))

    def test_navigation(self):
        """With the source navigation the raw sensors are not used."""
        tracker = StateTracker('navigation', TIMEOUTS)
        tracker.set_imu((9.0,) * 3, (9.0,) * 3, 0.0)
        self.assertFalse(tracker.state(0.0).attitude_valid)
        tracker.set_navigation((0.1, 0.2, 0.3), (0.0,) * 3, 5.0, (1.0, 0.0, 0.0), 0.0)
        state = tracker.state(0.0)
        self.assertEqual((state.roll, state.depth, state.u), (0.1, 5.0, 1.0))
        self.assertEqual(tracker.inputs, ('navigation', 'altitude'))

    def test_not_finite(self):
        """A sensor value that is NaN is marked invalid."""
        tracker = StateTracker('sensors', TIMEOUTS)
        tracker.set_depth(math.nan, 0.0)
        tracker.set_imu((math.nan, 0.0, 0.0), (0.0,) * 3, 0.0)
        state = tracker.state(0.0)
        self.assertFalse(state.depth_valid or state.attitude_valid)

    def test_wrong_source(self):
        """Only sensors and navigation exist; there is no ground truth option."""
        with self.assertRaises(ValueError):
            StateTracker('ground_truth', TIMEOUTS)


if __name__ == '__main__':
    unittest.main()
