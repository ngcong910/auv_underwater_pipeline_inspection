"""
Test templates for the modules the student writes.

All classes are skipped.  When a module is written: remove its `@unittest.skip` line, choose gains
that fit your design in the constant at the top of the class, and add your own tests.  The checks
describe what every correct implementation does; they do not say how.
"""

import math
import unittest

from auv_control.attitude_controller import AttitudeController, AttitudeParameters
from auv_control.depth_controller import DepthController, DepthParameters
from auv_control.pid import PID, PIDParameters
from auv_control.vehicle_state import MotionCommand, VehicleState
from auv_control.velocity_controller import VelocityController, VelocityParameters

DT = 0.02
GAINS = PIDParameters(kp=1.0, ki=0.1, kd=0.1, output_limit=2.0, integral_limit=1.0,
                      derivative_time_constant=0.05)


def state(**changes):
    """Return a level vehicle at rest, 5 m deep and 5 m above the bottom, all values valid."""
    values = {'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0, 'p': 0.0, 'q': 0.0, 'r': 0.0, 'depth': 5.0,
              'altitude': 5.0, 'u': 0.0, 'v': 0.0, 'w': 0.0, 'attitude_valid': True,
              'depth_valid': True, 'altitude_valid': True, 'velocity_valid': True}
    values.update(changes)
    return VehicleState(**values)


@unittest.skip('TODO(student): remove this line when PID is written')
class TestPID(unittest.TestCase):
    """Properties of one regulator."""

    def setUp(self):
        """Create a fresh regulator for every test."""
        self.pid = PID(GAINS)
        self.pid.reset()

    def test_no_error_no_output(self):
        """Zero error from the start gives zero output."""
        self.assertAlmostEqual(self.pid.update(0.0, DT), 0.0)

    def test_output_limit(self):
        """The output stays inside the limit, for errors of both signs."""
        for error in (1e3, -1e3):
            self.pid.reset()
            for _ in range(100):
                self.assertLessEqual(abs(self.pid.update(error, DT)), GAINS.output_limit)

    def test_no_wind_up(self):
        """After a long time in saturation the output leaves the limit soon."""
        for _ in range(5000):
            self.pid.update(100.0, DT)
        outputs = [self.pid.update(-1.0, DT) for _ in range(50)]
        self.assertLess(min(outputs), GAINS.output_limit)

    def test_invalid_input_is_forgotten(self):
        """One NaN must not spoil all later outputs."""
        self.pid.update(math.nan, DT)
        self.assertTrue(math.isfinite(self.pid.update(0.1, DT)))

    def test_no_time_passed(self):
        """A time step of zero gives a finite output."""
        self.pid.update(0.1, DT)
        self.assertTrue(math.isfinite(self.pid.update(0.2, 0.0)))


@unittest.skip('TODO(student): remove this line when AttitudeController is written')
class TestAttitudeController(unittest.TestCase):
    """Properties of the attitude controller."""

    def setUp(self):
        """Start level, heading north."""
        self.controller = AttitudeController(AttitudeParameters(GAINS, GAINS, GAINS))
        self.controller.reset(state())

    def test_only_moments(self):
        """Six finite numbers; the forces belong to the other controllers."""
        wrench = self.controller.update(MotionCommand(), state(roll=0.1), DT)
        self.assertEqual(len(wrench), 6)
        self.assertEqual(list(wrench[:3]), [0.0, 0.0, 0.0])

    def test_direction(self):
        """The moment works against the deviation on every axis."""
        for index, angle in enumerate(('roll', 'pitch', 'yaw')):
            self.controller.reset(state())
            wrench = self.controller.update(MotionCommand(), state(**{angle: 0.1}), DT)
            self.assertLess(wrench[3 + index], 0.0)

    def test_shortest_turn(self):
        """From 179 deg to -179 deg the vehicle turns by 2 deg, not by 358 deg."""
        self.controller.reset(state(yaw=math.radians(-179.0)))
        wrench = self.controller.update(MotionCommand(), state(yaw=math.radians(179.0)), DT)
        self.assertGreater(wrench[5], 0.0)

    def test_silent_imu(self):
        """Decide what happens without attitude; NaN means zero thrust for the whole vehicle."""
        self.fail('write this test for your design')


@unittest.skip('TODO(student): remove this line when DepthController is written')
class TestDepthController(unittest.TestCase):
    """Properties of the depth controller."""

    def setUp(self):
        """Take over at a depth of 5 m."""
        self.controller = DepthController(DepthParameters(GAINS))
        self.controller.reset(state())

    def test_direction(self):
        """Too deep gives a force upwards, which is negative."""
        self.assertLess(self.controller.update(MotionCommand(), state(depth=5.5), DT)[2], 0.0)
        self.controller.reset(state())
        self.assertGreater(self.controller.update(MotionCommand(), state(depth=4.5), DT)[2], 0.0)

    def test_pilot_changes_the_depth(self):
        """Decide how command.w and the depth setpoint work together."""
        self.fail('write this test for your design')

    def test_silent_pressure_sensor(self):
        """Decide what happens without depth; NaN means zero thrust for the whole vehicle."""
        self.fail('write this test for your design')


@unittest.skip('TODO(student): remove this line when VelocityController is written')
class TestVelocityController(unittest.TestCase):
    """Properties of the velocity controller."""

    def setUp(self):
        """Start at rest."""
        self.controller = VelocityController(VelocityParameters(GAINS, GAINS, GAINS))
        self.controller.reset(state())

    def test_direction(self):
        """Too slow gives a force along the wanted motion."""
        for index, axis in enumerate('uvw'):
            self.controller.reset(state())
            wrench = self.controller.update(MotionCommand(**{axis: 0.3}), state(), DT)
            self.assertGreater(wrench[index], 0.0)

    def test_no_bottom_lock(self):
        """Decide what happens without velocity; NaN means zero thrust for the whole vehicle."""
        self.fail('write this test for your design')


if __name__ == '__main__':
    unittest.main()
