"""Tests of one control step: modes, watchdogs, emergency stop and student controllers."""

import math
from pathlib import Path
import unittest

from auv_control.control_loop import (ACTIVE, ControlLoop, ControlSettings, DISABLED, LEVEL_ERROR,
                                      LEVEL_OK, LEVEL_WARN, NOT_IMPLEMENTED)
from auv_control.safety import MODE_AUTO, MODE_IDLE, MODE_MANUAL, MODE_TEST
from auv_control.thruster_allocation import ThrusterAllocation
from auv_control.vehicle_state import StateTracker
import numpy as np

CONFIG = Path(__file__).resolve().parents[1] / 'config' / 'thrusters.yaml'
ALLOCATION = ThrusterAllocation.from_file(CONFIG)
ZEROS = (0.0,) * 8
TIMEOUTS = {'imu': 0.1, 'pressure': 0.3, 'dvl': 0.5, 'altitude': 0.5, 'navigation': 0.3}


class FakeController:
    """Controller that returns a fixed answer and counts the calls."""

    def __init__(self, answer):
        """Keep the answer; an exception object is raised."""
        self.answer = answer
        self.resets = 0
        self.updates = []

    def reset(self, state):
        """Count the call."""
        self.resets += 1

    def update(self, command, state, dt):
        """Return the answer."""
        self.updates.append((command, state, dt))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def create_loop(controllers=None, **changes):
    """Return a loop without slew-rate effect, unless the test asks for one."""
    settings = {'open_loop_gain': [20.0, 30.0, 40.0, 0.0, 0.0, 2.0], 'max_velocity': [1.0] * 6,
                'max_wrench': [30.0, 24.0, 38.0, 6.0, 2.0, 9.0], 'max_force_rate': 1e6}
    settings.update(changes)
    return ControlLoop(ALLOCATION, ControlSettings(**settings),
                       StateTracker('sensors', TIMEOUTS), controllers or {})


class TestModes(unittest.TestCase):
    """Selection of the command."""

    def test_starts_at_zero(self):
        """Nothing received means nothing is driven."""
        output = create_loop().step(0.0)
        self.assertEqual(output.setpoints, ZEROS)
        self.assertEqual(output.mode, MODE_IDLE)

    def test_idle_ignores_commands(self):
        """IDLE gives zeros although a command arrives."""
        loop = create_loop()
        loop.set_mode(MODE_IDLE, 0.0)
        loop.set_command(MODE_MANUAL, [0.5, 0, 0, 0, 0, 0], 0.0)
        self.assertEqual(loop.step(0.0).setpoints, ZEROS)
        self.assertEqual(loop.status(0.0).level, LEVEL_OK)

    def test_open_loop_gain(self):
        """MANUAL multiplies the wanted velocity with the gain vector."""
        loop = create_loop()
        loop.set_mode(MODE_MANUAL, 0.0)
        loop.set_command(MODE_MANUAL, [0.5, 0.1, -0.2, 0.3, 0.3, 0.4], 0.0)
        output = loop.step(0.0)
        self.assertEqual(output.stop_reason, '')
        np.testing.assert_allclose(output.wrench, [10.0, 3.0, -8.0, 0.0, 0.0, 0.8], atol=1e-9)
        np.testing.assert_allclose(
            output.setpoints, loop.allocation.setpoints([10.0, 3.0, -8.0, 0.0, 0.0, 0.8]))

    def test_each_mode_uses_its_own_command(self):
        """The commands of the other modes have no influence."""
        loop = create_loop()
        loop.set_command(MODE_MANUAL, [0.1, 0, 0, 0, 0, 0], 0.0)
        loop.set_command(MODE_AUTO, [0.2, 0, 0, 0, 0, 0], 0.0)
        loop.set_command(MODE_TEST, [3.0, 0, 0, 0, 0, 0], 0.0)
        for mode, force in ((MODE_MANUAL, 2.0), (MODE_AUTO, 4.0), (MODE_TEST, 3.0)):
            loop.set_mode(mode, 0.0)
            self.assertAlmostEqual(loop.step(0.0).wrench[0], force)

    def test_limits(self):
        """Velocity and wrench are limited per axis."""
        loop = create_loop()
        loop.set_mode(MODE_MANUAL, 0.0)
        loop.set_command(MODE_MANUAL, [9.0, 0, 0, 0, 0, 0], 0.0)
        self.assertAlmostEqual(loop.step(0.0).wrench[0], 20.0)
        loop.set_mode(MODE_TEST, 0.0)
        loop.set_command(MODE_TEST, [0, 0, 0, 0, 100.0, 0], 0.0)
        self.assertAlmostEqual(loop.step(0.0).wrench[4], 2.0)

    def test_saturation_is_reported(self):
        """A wrench that is too large as a whole is scaled down and reported once."""
        loop = create_loop()
        loop.set_mode(MODE_TEST, 0.0)
        loop.set_command(MODE_TEST, [30.0, 20.0, 0, 0, 0, 0], 0.0)
        output = loop.step(0.0)
        self.assertGreater(output.saturation_ratio, 1.0)
        self.assertAlmostEqual(output.wrench[0] / output.wrench[1], 1.5)
        self.assertEqual(loop.status(0.0).level, LEVEL_WARN)

    def test_slew_rate(self):
        """The force of one thruster changes by at most max_force_rate * dt."""
        loop = create_loop(max_force_rate=50.0)
        loop.set_mode(MODE_TEST, 0.0)
        last = np.zeros(8)
        for index in range(1, 30):
            loop.set_command(MODE_TEST, [20.0, 0, 0, 0, 0, 0], index * 0.02)
            forces = loop.allocation.setpoint_to_force(loop.step(index * 0.02).setpoints)
            self.assertLessEqual(np.abs(forces - last).max(), 50.0 * 0.02 + 1e-9)
            last = forces
        np.testing.assert_allclose(loop.allocation.wrench_from_forces(last),
                                   [20.0, 0, 0, 0, 0, 0], atol=1e-9)
        loop.set_mode(MODE_IDLE, 0.6)
        self.assertEqual(loop.step(0.6).setpoints, ZEROS)  # a stop is immediate


class TestStops(unittest.TestCase):
    """Everything that must give zero thrust."""

    def drive(self, **changes):
        """Return a loop that is driving in MANUAL at the time 0."""
        loop = create_loop(**changes)
        loop.set_mode(MODE_MANUAL, 0.0)
        loop.set_command(MODE_MANUAL, [0.5, 0, 0, 0, 0, 0], 0.0)
        self.assertNotEqual(loop.step(0.0).setpoints, ZEROS)
        return loop

    def test_old_command(self):
        """The command watchdog works in every mode."""
        for mode in (MODE_MANUAL, MODE_AUTO, MODE_TEST):
            loop = create_loop()
            loop.set_mode(mode, 0.0)
            self.assertIn('received', loop.step(0.0).stop_reason)
            loop.set_command(mode, [0.5, 0, 0, 0, 0, 0], 0.0)
            self.assertNotEqual(loop.step(0.5).setpoints, ZEROS)
            output = loop.step(0.51)
            self.assertEqual(output.setpoints, ZEROS)
            self.assertIn('older', output.stop_reason)

    def test_old_mode(self):
        """A closed operator terminal stops the vehicle although commands still arrive."""
        loop = self.drive()
        loop.set_command(MODE_MANUAL, [0.5, 0, 0, 0, 0, 0], 2.1)
        self.assertEqual(loop.step(2.1).setpoints, ZEROS)
        self.assertEqual(loop.status(2.1).level, LEVEL_WARN)

    def test_not_finite(self):
        """A command with NaN or infinity never reaches the thrusters."""
        for bad in (math.nan, math.inf, -math.inf):
            for mode in (MODE_MANUAL, MODE_TEST):
                for axis in range(6):
                    loop = create_loop()
                    loop.set_mode(mode, 0.0)
                    values = [0.1] * 6
                    values[axis] = bad
                    loop.set_command(mode, values, 0.0)
                    output = loop.step(0.0)
                    self.assertEqual(output.setpoints, ZEROS)
                    self.assertIn('NaN', output.stop_reason)

    def test_emergency_stop(self):
        """The stop is immediate, stays, and needs reset plus a fresh command."""
        loop = self.drive()
        loop.trigger_stop('button')
        self.assertEqual(loop.step(0.02).setpoints, ZEROS)
        self.assertEqual(loop.status(0.02).level, LEVEL_ERROR)
        loop.set_mode(MODE_MANUAL, 1.0)
        loop.set_command(MODE_MANUAL, [0.5, 0, 0, 0, 0, 0], 1.0)
        self.assertEqual(loop.step(1.0).setpoints, ZEROS)
        self.assertTrue(loop.reset_stop()[0])
        self.assertEqual(loop.step(1.0).setpoints, ZEROS)  # the old command does not count
        loop.set_mode(MODE_MANUAL, 1.1)
        loop.set_command(MODE_MANUAL, [0.5, 0, 0, 0, 0, 0], 1.1)
        self.assertNotEqual(loop.step(1.1).setpoints, ZEROS)
        self.assertTrue(loop.reset_stop()[0])  # nothing to release is no error

    def test_no_automatic_restart(self):
        """After the release AUTO stays blocked until another mode was selected."""
        loop = create_loop()
        for time in (0.0, 0.1):
            loop.set_mode(MODE_AUTO, time)
            loop.set_command(MODE_AUTO, [0.5, 0, 0, 0, 0, 0], time)
            if time == 0.0:
                self.assertNotEqual(loop.step(time).setpoints, ZEROS)
                loop.trigger_stop('test')
                loop.reset_stop()
        self.assertEqual(loop.step(0.1).setpoints, ZEROS)
        loop.set_mode(MODE_MANUAL, 0.2)
        loop.set_mode(MODE_AUTO, 0.3)
        loop.set_command(MODE_AUTO, [0.5, 0, 0, 0, 0, 0], 0.3)
        self.assertNotEqual(loop.step(0.3).setpoints, ZEROS)

    def test_log_only_on_change(self):
        """A lasting state is written to the log once."""
        loop = create_loop()
        for index in range(100):
            loop.step(index * 0.02)
        self.assertEqual(len(loop.take_notes()), 1)
        self.assertEqual(loop.take_notes(), [])


class TestControllers(unittest.TestCase):
    """Handling of the modules written by the student."""

    def run_with(self, controller, mode=MODE_MANUAL):
        """Return the loop and the output of one step with one controller."""
        loop = create_loop({'depth_controller': controller})
        loop.set_mode(mode, 0.0)
        loop.set_command(mode, [0.5, 0, 0, 0, 0, 0], 0.0)
        return loop, loop.step(0.0)

    def test_disabled(self):
        """None means switched off; the open-loop part still works."""
        loop, output = self.run_with(None)
        self.assertAlmostEqual(output.wrench[0], 10.0)
        self.assertEqual(loop.status(0.0).values['depth_controller'], DISABLED)

    def test_output_is_added(self):
        """The wrench of the controller is added to the open-loop part."""
        controller = FakeController([0.0, 0.0, 5.0, 0.0, 0.0, 0.0])
        loop, output = self.run_with(controller)
        np.testing.assert_allclose(output.wrench, [10.0, 0, 5.0, 0, 0, 0], atol=1e-9)
        self.assertEqual(loop.status(0.0).values['depth_controller'], ACTIVE)
        self.assertEqual(controller.resets, 1)
        self.assertGreater(controller.updates[0][2], 0.0)

    def test_not_used_in_test_mode(self):
        """TEST sends the wrench without any controller."""
        controller = FakeController([0.0, 0.0, 5.0, 0.0, 0.0, 0.0])
        _, output = self.run_with(controller, MODE_TEST)
        self.assertAlmostEqual(output.wrench[2], 0.0)
        self.assertEqual(controller.updates, [])

    def test_not_implemented(self):
        """A skeleton contributes nothing, is reported once and does not stop the vehicle."""
        loop, output = self.run_with(FakeController(NotImplementedError('TODO(student)')))
        self.assertAlmostEqual(output.wrench[0], 10.0)
        for index in range(1, 20):
            loop.step(index * 0.02)
        notes = [text for _, text in loop.take_notes() if 'depth_controller' in text]
        self.assertEqual(len(notes), 1)
        report = loop.status(0.0)
        self.assertEqual(report.level, LEVEL_WARN)
        self.assertEqual(report.values['depth_controller'], NOT_IMPLEMENTED)

    def test_exception_is_an_emergency_stop(self):
        """A bug in a controller stops the vehicle, not the node."""
        for answer in (ZeroDivisionError('x'), [1.0, 2.0], None, 'abc'):
            loop, output = self.run_with(FakeController(answer))
            self.assertEqual(output.setpoints, ZEROS)
            self.assertTrue(loop.estop.active)
            self.assertIn('depth_controller', loop.estop.reason)

    def test_failed_controller_gets_another_chance(self):
        """After the reset the controller is called again."""
        controller = FakeController(ZeroDivisionError('x'))
        loop, _ = self.run_with(controller)
        controller.answer = [0.0] * 6
        loop.reset_stop()
        loop.set_mode(MODE_MANUAL, 0.1)
        loop.set_command(MODE_MANUAL, [0.5, 0, 0, 0, 0, 0], 0.1)
        self.assertAlmostEqual(loop.step(0.1).wrench[0], 10.0)

    def test_nan_gives_zero_until_it_is_gone(self):
        """A controller that returns NaN (invalid feedback) gives zeros but no latched stop."""
        controller = FakeController([math.nan] + [0.0] * 5)
        loop, output = self.run_with(controller)
        self.assertEqual(output.setpoints, ZEROS)
        self.assertFalse(loop.estop.active)
        controller.answer = [0.0] * 6
        self.assertNotEqual(loop.step(0.02).setpoints, ZEROS)

    def test_reset_after_every_pause(self):
        """The controller is reset after a stop and after a change of the mode."""
        controller = FakeController([0.0] * 6)
        loop, _ = self.run_with(controller)
        loop.step(0.02)
        self.assertEqual(controller.resets, 1)
        loop.set_mode(MODE_AUTO, 0.04)
        loop.set_command(MODE_AUTO, [0.0] * 6, 0.04)
        loop.step(0.04)
        self.assertEqual(controller.resets, 2)
        loop.step(1.0)  # command too old
        loop.set_mode(MODE_AUTO, 1.1)
        loop.set_command(MODE_AUTO, [0.0] * 6, 1.1)
        loop.step(1.1)
        self.assertEqual(controller.resets, 3)
        self.assertLessEqual(max(dt for _, _, dt in controller.updates), 0.1)


class TestSettings(unittest.TestCase):
    """Settings that cannot work are refused at the start."""

    def test_wrong_vectors(self):
        """Six finite numbers >= 0 are needed."""
        for value in ([1.0] * 5, [math.nan] * 6, [-1.0] * 6):
            for name in ('open_loop_gain', 'max_velocity', 'max_wrench'):
                with self.assertRaises(ValueError):
                    create_loop(**{name: value})

    def test_wrong_limits(self):
        """No value may switch a watchdog off by accident; only mode_timeout = 0 does it."""
        for name in ('command_timeout', 'max_force_rate', 'period', 'mode_timeout'):
            for value in (-1.0, math.nan, math.inf):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    create_loop(**{name: value})
        with self.assertRaises(ValueError):
            create_loop(command_timeout=0.0)
        loop = create_loop(mode_timeout=0.0)
        loop.set_mode(MODE_MANUAL, 0.0)
        loop.set_command(MODE_MANUAL, [0.5, 0, 0, 0, 0, 0], 1000.0)
        self.assertNotEqual(loop.step(1000.0).setpoints, ZEROS)


if __name__ == '__main__':
    unittest.main()
