"""Tests of the safety functions."""

import math
import unittest

from auv_control.safety import (all_finite, CommandWatchdog, EmergencyStop, FreshnessMonitor,
                                MODE_AUTO, MODE_IDLE, MODE_MANUAL, MODE_TEST, ModeSupervisor,
                                saturate, SlewRateLimiter)


class TestNumbers(unittest.TestCase):
    """Finite check and saturation."""

    def test_all_finite(self):
        """A NaN or infinite value is found at any position."""
        self.assertTrue(all_finite([0.0, -1.0, 1e300]))
        self.assertTrue(all_finite([]))
        for bad in (math.nan, math.inf, -math.inf):
            self.assertFalse(all_finite([0.0, bad]))

    def test_saturate(self):
        """Every axis has its own limit."""
        self.assertEqual(saturate([2.0, -3.0, 0.5], [1.0, 2.0, 1.0]), [1.0, -2.0, 0.5])
        with self.assertRaises(ValueError):
            saturate([1.0], [1.0, 2.0])


class TestSlewRateLimiter(unittest.TestCase):
    """Rate limit of the thruster forces."""

    def test_reaches_the_target_in_time(self):
        """10 N at 50 N/s need 0.2 s."""
        limiter = SlewRateLimiter(50.0, 2)
        for step in range(1, 11):
            value = limiter.step([10.0, -5.0], 0.02)
            self.assertAlmostEqual(value[0], step)
            self.assertAlmostEqual(value[1], -step / 2.0)  # straight line in force space
        self.assertEqual(limiter.step([10.0, -5.0], 0.02), [10.0, -5.0])

    def test_reset_is_immediate(self):
        """A stop is never slowed down."""
        limiter = SlewRateLimiter(1.0, 1)
        limiter.step([1.0], 1.0)
        limiter.reset()
        self.assertEqual(limiter.value, [0.0])

    def test_no_time_no_change(self):
        """A step of zero or negative length changes nothing."""
        limiter = SlewRateLimiter(1.0, 1)
        self.assertEqual(limiter.step([1.0], 0.0), [0.0])
        self.assertEqual(limiter.step([1.0], -1.0), [0.0])

    def test_wrong_settings(self):
        """Rates that make no sense are refused."""
        for rate in (0.0, -1.0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                SlewRateLimiter(rate, 8)
        with self.assertRaises(ValueError):
            SlewRateLimiter(1.0, 8).step([0.0] * 7, 0.1)


class TestWatchdogs(unittest.TestCase):
    """Command watchdog and sensor freshness."""

    def test_watchdog(self):
        """A value is fresh up to the timeout; nothing received means stale."""
        dog = CommandWatchdog(0.5)
        self.assertFalse(dog.is_fresh(0.0))
        self.assertEqual(dog.age(0.0), math.inf)
        dog.feed(10.0)
        self.assertTrue(dog.is_fresh(10.5))
        self.assertFalse(dog.is_fresh(10.51))
        dog.clear()
        self.assertFalse(dog.is_fresh(10.0))
        with self.assertRaises(ValueError):
            CommandWatchdog(0.0)

    def test_monitor(self):
        """Every input has its own timeout."""
        monitor = FreshnessMonitor({'imu': 0.1, 'dvl': 0.5})
        self.assertEqual(monitor.stale(0.0), ['imu', 'dvl'])
        monitor.feed('imu', 1.0)
        monitor.feed('dvl', 1.0)
        self.assertEqual(monitor.stale(1.05), [])
        self.assertEqual(monitor.stale(1.3), ['imu'])
        self.assertAlmostEqual(monitor.age('dvl', 1.3), 0.3)
        self.assertEqual(monitor.names, ('imu', 'dvl'))


class TestEmergencyStop(unittest.TestCase):
    """The stop is latched."""

    def test_latch(self):
        """Only reset releases it, the first reason is kept."""
        stop = EmergencyStop()
        self.assertFalse(stop.active)
        self.assertTrue(stop.trigger('first'))
        self.assertFalse(stop.trigger('second'))
        self.assertTrue(stop.active)
        self.assertEqual(stop.reason, 'first')
        self.assertTrue(stop.reset())
        self.assertFalse(stop.active)
        self.assertFalse(stop.reset())


class TestModeSupervisor(unittest.TestCase):
    """Which mode is in force."""

    def test_no_message(self):
        """Without a message the mode is IDLE and the reason is given."""
        mode, reason = ModeSupervisor(2.0).current(0.0)
        self.assertEqual(mode, MODE_IDLE)
        self.assertIn('no operating mode', reason)

    def test_timeout(self):
        """A silent operator means IDLE."""
        modes = ModeSupervisor(2.0)
        modes.request('MANUAL', 0.0)
        self.assertEqual(modes.current(1.9), (MODE_MANUAL, ''))
        mode, reason = modes.current(2.1)
        self.assertEqual(mode, MODE_IDLE)
        self.assertIn('older', reason)

    def test_no_limit(self):
        """A timeout of 0 keeps the last mode, but a first message is still needed."""
        modes = ModeSupervisor(0.0)
        self.assertEqual(modes.current(0.0)[0], MODE_IDLE)
        modes.request('AUTO', 0.0)
        self.assertEqual(modes.current(1e6)[0], MODE_AUTO)

    def test_text(self):
        """Case and blanks do not matter, unknown words mean IDLE."""
        modes = ModeSupervisor(2.0)
        self.assertTrue(modes.request(' auto ', 0.0))
        self.assertEqual(modes.current(0.0)[0], MODE_AUTO)
        self.assertFalse(modes.request('FULL SPEED', 0.0))
        self.assertEqual(modes.current(0.0)[0], MODE_IDLE)

    def test_lock_after_a_stop(self):
        """AUTO and TEST need a new selection, repeating them is not enough."""
        for automatic in (MODE_AUTO, MODE_TEST):
            modes = ModeSupervisor(2.0)
            modes.request(automatic, 0.0)
            modes.lock()
            modes.request(automatic, 0.1)
            mode, reason = modes.current(0.1)
            self.assertEqual(mode, MODE_IDLE)
            self.assertIn('refused', reason)
            modes.request(MODE_MANUAL, 0.2)
            self.assertEqual(modes.current(0.2), (MODE_MANUAL, ''))
            modes.request(automatic, 0.3)
            self.assertEqual(modes.current(0.3), (automatic, ''))


if __name__ == '__main__':
    unittest.main()
