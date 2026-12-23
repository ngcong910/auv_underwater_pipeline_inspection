"""Tests of the message parsers, the validity rules and the age of the sensor data."""

import math
import unittest

from auv_navigation import frames
from auv_navigation.node_support import Level
from auv_navigation.sensor_processing import (
    ALTITUDE, DVL, IMU, parse_altitude, parse_dvl, parse_imu, parse_pipeline_centerline,
    parse_pipeline_pose, parse_pressure, PIPELINE_CENTERLINE, PIPELINE_POSE, PRESSURE,
    SensorParameters, SensorProcessor)
import fake_messages as fake
import numpy as np

DEFAULTS = SensorParameters()


class TestImu(unittest.TestCase):
    """sensor_msgs/Imu."""

    def test_level_and_at_rest(self):
        sample = parse_imu(fake.imu(stamp=12.25), DEFAULTS)
        self.assertTrue(sample.valid)
        self.assertEqual(sample.problem, '')
        self.assertAlmostEqual(sample.stamp, 12.25)
        np.testing.assert_allclose(sample.rpy, [0.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(sample.linear_acceleration, [0.0, 0.0, -9.81])
        self.assertEqual(sample.orientation_covariance.shape, (3, 3))

    def test_angles_and_rates_are_kept(self):
        angles = np.radians([10.0, -8.0, 170.0])
        sample = parse_imu(fake.imu(rpy=angles, rates=(0.1, -0.2, 0.3)), DEFAULTS)
        np.testing.assert_allclose(sample.rpy, angles, atol=1e-12)
        np.testing.assert_allclose(sample.angular_velocity, [0.1, -0.2, 0.3])

    def test_orientation_turns_body_vectors_into_the_world(self):
        # nose up by 30 deg: the forward axis points up, which is -z in NED
        sample = parse_imu(fake.imu(rpy=(0.0, math.radians(30.0), 0.0)), DEFAULTS)
        forward = frames.quaternion_to_matrix(sample.orientation) @ [1.0, 0.0, 0.0]
        np.testing.assert_allclose(forward, [math.cos(math.pi / 6), 0.0, -0.5], atol=1e-12)

    def test_slightly_wrong_length_is_normalised(self):
        sample = parse_imu(fake.imu(orientation=(0.0, 0.0, 0.0, 1.02)), DEFAULTS)
        self.assertTrue(sample.valid)
        self.assertAlmostEqual(float(np.linalg.norm(sample.orientation)), 1.0)

    def test_bad_orientation_is_nan_but_the_rates_stay(self):
        for wrong in ((0.0, 0.0, 0.0, 0.0), (math.nan, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0, 1.0)):
            with self.subTest(orientation=wrong):
                sample = parse_imu(fake.imu(orientation=wrong, rates=(0.1, 0.2, 0.3)), DEFAULTS)
                self.assertFalse(sample.valid)
                self.assertIn('unit quaternion', sample.problem)
                self.assertTrue(np.isnan(sample.rpy).all())
                np.testing.assert_allclose(sample.angular_velocity, [0.1, 0.2, 0.3])

    def test_minus_one_covariance_means_not_measured(self):
        message = fake.imu()
        message.orientation_covariance[0] = -1.0
        message.linear_acceleration_covariance[0] = -1.0
        sample = parse_imu(message, DEFAULTS)
        self.assertFalse(sample.valid)
        self.assertIn('no orientation', sample.problem)
        self.assertIn('no linear acceleration', sample.problem)
        self.assertTrue(np.isnan(sample.linear_acceleration).all())
        self.assertTrue(np.isfinite(sample.angular_velocity).all())

    def test_mounting_angle_is_removed(self):
        # The IMU is turned by 90 deg to the right; the body itself is level and heads north.
        mounted = SensorParameters(imu_mount_rpy_deg=(0.0, 0.0, 90.0))
        message = fake.imu(rpy=(0.0, 0.0, math.radians(90.0)), rates=(0.0, -0.5, 0.0))
        sample = parse_imu(message, mounted)
        np.testing.assert_allclose(sample.rpy, [0.0, 0.0, 0.0], atol=1e-12)
        # sensor y points backwards (-x of the body): -0.5 about it is +0.5 about the body x axis
        np.testing.assert_allclose(sample.angular_velocity, [0.5, 0.0, 0.0], atol=1e-12)

    def test_samples_cannot_be_changed(self):
        sample = parse_imu(fake.imu(), DEFAULTS)
        with self.assertRaises(ValueError):
            sample.angular_velocity[0] = 1.0


class TestPressure(unittest.TestCase):
    """sensor_msgs/FluidPressure."""

    def test_gauge_pressure_becomes_depth(self):
        sample = parse_pressure(fake.pressure(1025.0 * 9.81 * 28.6), DEFAULTS)
        self.assertTrue(sample.valid)
        self.assertAlmostEqual(sample.depth, 28.6)

    def test_no_atmospheric_pressure_is_subtracted(self):
        self.assertAlmostEqual(parse_pressure(fake.pressure(0.0), DEFAULTS).depth, 0.0)

    def test_variance_is_converted_to_metres(self):
        sample = parse_pressure(fake.pressure(1000.0, variance=20.0 ** 2), DEFAULTS)
        self.assertAlmostEqual(math.sqrt(sample.depth_variance), 20.0 / (1025.0 * 9.81))

    def test_clipped_and_broken_readings_are_not_valid(self):
        for value, text in ((1.0e6, 'clipped'), (math.nan, 'not finite'), (math.inf, 'finite')):
            with self.subTest(pressure=value):
                sample = parse_pressure(fake.pressure(value), DEFAULTS)
                self.assertFalse(sample.valid)
                self.assertIn(text, sample.problem)
                self.assertTrue(math.isnan(sample.depth))


class TestDvl(unittest.TestCase):
    """stonefish_ros2/DVL."""

    def test_velocity_with_bottom_lock(self):
        sample = parse_dvl(fake.dvl((0.3, -0.1, 0.05), altitude=1.7), DEFAULTS)
        self.assertTrue(sample.valid)
        self.assertTrue(sample.bottom_lock)
        self.assertAlmostEqual(sample.altitude, 1.7)
        np.testing.assert_allclose(sample.velocity, [0.3, -0.1, 0.05])

    def test_without_bottom_lock_the_velocity_is_not_a_measurement(self):
        # This is what the simulator sends: noise around zero and an ordinary covariance.
        sample = parse_dvl(fake.dvl((0.001, -0.002, 0.0005), altitude=-1.0), DEFAULTS)
        self.assertFalse(sample.valid)
        self.assertFalse(sample.bottom_lock)
        self.assertEqual(sample.problem, 'no bottom lock')
        self.assertTrue(np.isnan(sample.velocity).all())
        self.assertTrue(math.isnan(sample.altitude))

    def test_minus_one_covariance_marks_the_velocity_only(self):
        sample = parse_dvl(fake.dvl((0.3, 0.0, 0.0), altitude=2.0, variance=-1.0), DEFAULTS)
        self.assertFalse(sample.valid)
        self.assertTrue(sample.bottom_lock)
        self.assertAlmostEqual(sample.altitude, 2.0)
        self.assertTrue(np.isnan(sample.velocity).all())

    def test_broken_numbers(self):
        self.assertFalse(parse_dvl(fake.dvl((math.nan, 0.0, 0.0)), DEFAULTS).valid)
        self.assertFalse(parse_dvl(fake.dvl(altitude=math.nan), DEFAULTS).valid)

    def test_upside_down_dvl(self):
        # Older robot files mount the DVL with rpy = (0, 180 deg, 0): x and z point backwards.
        mounted = SensorParameters(dvl_mount_rpy_deg=(0.0, 180.0, 0.0))
        sample = parse_dvl(fake.dvl((-0.4, 0.1, -0.2)), mounted)
        np.testing.assert_allclose(sample.velocity, [0.4, 0.1, 0.2], atol=1e-12)


class TestAltitude(unittest.TestCase):
    """sensor_msgs/Range."""

    def test_ordinary_value(self):
        sample = parse_altitude(fake.altitude(3.25))
        self.assertTrue(sample.valid)
        self.assertAlmostEqual(sample.altitude, 3.25)
        self.assertAlmostEqual(sample.max_range, 50.0)

    def test_minus_one_is_no_bottom_lock(self):
        for value in (-1.0, math.nan, math.inf, -math.inf):
            with self.subTest(range=value):
                sample = parse_altitude(fake.altitude(value))
                self.assertFalse(sample.valid)
                self.assertEqual(sample.problem, 'no bottom lock')
                self.assertTrue(math.isnan(sample.altitude))

    def test_outside_the_range(self):
        self.assertFalse(parse_altitude(fake.altitude(50.5)).valid)
        self.assertFalse(parse_altitude(fake.altitude(0.01)).valid)

    def test_limits_rounded_to_single_precision_are_accepted(self):
        low = float(np.float32(0.05))
        self.assertTrue(parse_altitude(fake.altitude(low, low=low)).valid)


class TestPipelineInputs(unittest.TestCase):
    """Measurements of auv_perception."""

    def test_pose(self):
        sample = parse_pipeline_pose(fake.pipeline_pose((1.5, -0.2, 1.1)))
        self.assertTrue(sample.valid)
        np.testing.assert_allclose(sample.position, [1.5, -0.2, 1.1])
        self.assertEqual(sample.covariance.shape, (6, 6))

    def test_broken_pose(self):
        self.assertFalse(parse_pipeline_pose(fake.pipeline_pose((math.nan, 0.0, 0.0))).valid)
        wrong = parse_pipeline_pose(fake.pipeline_pose(orientation=(0.0, 0.0, 0.0, 0.0)))
        self.assertFalse(wrong.valid)
        self.assertTrue(np.isnan(wrong.position).all())

    def test_centerline(self):
        sample = parse_pipeline_centerline(fake.centerline([(0.5, 1.0), (0.45, 0.5)]))
        self.assertTrue(sample.valid)
        np.testing.assert_allclose(sample.points, [[0.5, 1.0], [0.45, 0.5]])

    def test_centerline_needs_two_finite_points(self):
        for points in ([], [(0.5, 0.5)], [(0.5, 0.5), (math.nan, 0.1)]):
            with self.subTest(points=points):
                sample = parse_pipeline_centerline(fake.centerline(points))
                self.assertFalse(sample.valid)
                self.assertEqual(sample.points.shape, (0, 2))


class TestSensorProcessor(unittest.TestCase):
    """Newest sample, age and status of every input."""

    def setUp(self):
        self.sensors = SensorProcessor(DEFAULTS)

    def feed_all(self, now):
        self.sensors.on_imu(fake.imu(stamp=now), now)
        self.sensors.on_pressure(fake.pressure(1.0e5, stamp=now), now)
        self.sensors.on_dvl(fake.dvl(stamp=now), now)
        self.sensors.on_altitude(fake.altitude(2.0, stamp=now), now)

    def test_nothing_received(self):
        self.assertEqual(self.sensors.missing(5.0), [IMU, PRESSURE, DVL, ALTITUDE])
        snapshot = self.sensors.snapshot(5.0)
        self.assertIsNone(snapshot.imu)
        self.assertFalse(snapshot.usable(IMU))
        self.assertEqual(self.sensors.age(IMU, 5.0), math.inf)

    def test_every_input_has_its_own_timeout(self):
        self.feed_all(10.0)
        self.assertEqual(self.sensors.missing(10.05), [])
        self.assertEqual(self.sensors.missing(10.2), [IMU])
        self.assertEqual(self.sensors.missing(10.4), [IMU, PRESSURE])
        self.assertEqual(self.sensors.missing(10.6), [IMU, PRESSURE, DVL, ALTITUDE])

    def test_usable_means_fresh_and_valid(self):
        self.sensors.on_dvl(fake.dvl(altitude=-1.0, stamp=3.0), 3.0)
        snapshot = self.sensors.snapshot(3.1)
        self.assertIn(DVL, snapshot.fresh)
        self.assertFalse(snapshot.usable(DVL))
        self.sensors.on_dvl(fake.dvl(altitude=2.0, stamp=3.2), 3.2)
        self.assertTrue(self.sensors.snapshot(3.3).usable(DVL))
        self.assertFalse(self.sensors.snapshot(4.0).usable(DVL))

    def test_late_and_repeated_messages_are_dropped(self):
        self.assertIsNotNone(self.sensors.on_imu(fake.imu(stamp=2.00), 2.0))
        self.assertIsNone(self.sensors.on_imu(fake.imu(stamp=2.00), 2.01))
        self.assertIsNone(self.sensors.on_imu(fake.imu(stamp=1.99), 2.02))
        self.assertIsNotNone(self.sensors.on_imu(fake.imu(stamp=2.01), 2.03))
        self.assertAlmostEqual(self.sensors.snapshot(2.03).imu.stamp, 2.01)

    def test_repeated_messages_do_not_look_fresh(self):
        self.sensors.on_imu(fake.imu(stamp=2.0), 2.0)
        self.sensors.on_imu(fake.imu(stamp=2.0), 2.5)
        self.assertFalse(self.sensors.is_fresh(IMU, 2.5))

    def test_clock_that_starts_again_is_accepted(self):
        self.sensors.on_imu(fake.imu(stamp=100.0), 100.0)
        self.assertFalse(self.sensors.is_fresh(IMU, 3.0), 'a sample from the future is not fresh')
        self.assertIsNotNone(self.sensors.on_imu(fake.imu(stamp=3.0), 3.0))
        self.assertTrue(self.sensors.is_fresh(IMU, 3.05))

    def test_pipeline_inputs_are_optional(self):
        self.feed_all(1.0)
        self.assertEqual(self.sensors.missing(1.0), [])
        self.sensors.on_pipeline_pose(fake.pipeline_pose(stamp=1.0), 1.0)
        self.sensors.on_pipeline_centerline(fake.centerline([(0.5, 1.0), (0.5, 0.0)]), 1.0)
        snapshot = self.sensors.snapshot(1.1)
        self.assertTrue(snapshot.usable(PIPELINE_POSE))
        self.assertTrue(snapshot.usable(PIPELINE_CENTERLINE))

    def test_status_entries(self):
        for step in range(5):
            self.feed_all(20.0 + 0.1 * step)
        self.sensors.on_dvl(fake.dvl(altitude=-1.0, stamp=20.45), 20.45)
        entries = {entry.name: entry for entry in self.sensors.entries('in/', 20.46)}
        self.assertEqual(entries['in/imu'].level, Level.OK)
        self.assertEqual(entries['in/imu'].values['rate_hz'], '10.0')
        self.assertEqual(entries['in/dvl'].level, Level.WARN)
        self.assertEqual(entries['in/dvl'].message, 'no bottom lock')
        self.assertEqual(entries['in/pipeline_pose'].level, Level.OK)
        late = {entry.name: entry for entry in self.sensors.entries('in/', 25.0)}
        self.assertEqual(late['in/pressure'].level, Level.STALE)

    def pressure_status(self, now):
        """Return the status entry of the pressure sensor."""
        return next(entry for entry in self.sensors.entries('', now) if entry.name == PRESSURE)

    def test_age_counts_from_the_stamp(self):
        """A measurement that needed 0.4 s to arrive is already too old."""
        self.sensors.on_pressure(fake.pressure(1.0e5, stamp=10.0), 10.4)
        self.assertAlmostEqual(self.sensors.age(PRESSURE, 10.4), 0.4)
        self.assertFalse(self.sensors.snapshot(10.4).usable(PRESSURE))
        self.assertIn('0.40 s late', self.pressure_status(10.4).message)
        self.sensors.on_pressure(fake.pressure(1.0e5, stamp=10.5), 10.6)
        self.assertTrue(self.sensors.snapshot(10.7).usable(PRESSURE))
        self.assertFalse(self.sensors.snapshot(10.9).usable(PRESSURE))

    def test_wrong_clocks_are_reported(self):
        self.sensors.on_pressure(fake.pressure(1.0e5, stamp=5.0), 1000.0)
        entry = self.pressure_status(1000.0)
        self.assertEqual(entry.level, Level.STALE)
        self.assertIn('use_sim_time', entry.message)

    def test_sender_whose_clock_is_ahead(self):
        """Then the age counts from the reception, so the input still becomes stale."""
        self.sensors.on_pressure(fake.pressure(1.0e5, stamp=100.0), 10.0)
        self.assertTrue(self.sensors.is_fresh(PRESSURE, 10.1))
        self.assertIn('use_sim_time', self.pressure_status(10.1).message)
        self.assertFalse(self.sensors.is_fresh(PRESSURE, 10.5))
        self.assertIn('silent', self.pressure_status(10.5).message)


class TestParameters(unittest.TestCase):
    """Settings that make no sense are refused."""

    def test_wrong_values(self):
        for name in ('water_density', 'gravity', 'pressure_max', 'imu_timeout_s'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                SensorParameters(**{name: 0.0})


if __name__ == '__main__':
    unittest.main()
