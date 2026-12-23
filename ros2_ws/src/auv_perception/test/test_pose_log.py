"""Tests of the recorder files, the spacing rule and the pose buffer."""

import csv
import math
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

from auv_perception.pose_log import (
    POSE_COLUMNS, pose_from_odometry, PoseBuffer, PoseLog, SAMPLE_COLUMNS, SPACING_DISTANCE,
    SPACING_TIME, SpacingRule, VehiclePose)
import yaml


def vector(x, y, z):
    """Build a geometry_msgs/Point or Vector3."""
    return SimpleNamespace(x=x, y=y, z=z)


def odometry(position=(1.0, 2.0, 3.0), turn=(0.0, 0.0, 0.0, 1.0), linear=(0.3, 0.0, 0.0),
             angular=(0.0, 0.0, 0.1), sec=5, nanosec=250000000):
    """Build a nav_msgs/Odometry."""
    orientation = SimpleNamespace(x=turn[0], y=turn[1], z=turn[2], w=turn[3])
    return SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nanosec)),
        pose=SimpleNamespace(pose=SimpleNamespace(
            position=vector(*position), orientation=orientation)),
        twist=SimpleNamespace(twist=SimpleNamespace(
            linear=vector(*linear), angular=vector(*angular))))


def pose(stamp, x=0.0):
    """Return a pose at a time."""
    seconds = math.floor(stamp)
    return VehiclePose(seconds, round((stamp - seconds) * 1e9), (x, 0.0, 2.0), (0.0, 0.0, 0.0),
                       (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


def read(path):
    """Return header and lines of a CSV file."""
    with open(path, encoding='utf-8', newline='') as stream:
        rows = list(csv.reader(stream))
    return rows[0], rows[1:]


class TestPoseFromOdometry(unittest.TestCase):
    """nav_msgs/Odometry."""

    def test_values(self):
        half = math.radians(90.0) / 2
        result = pose_from_odometry(odometry(turn=(0.0, 0.0, math.sin(half), math.cos(half))))
        self.assertEqual(result.position, (1.0, 2.0, 3.0))
        self.assertAlmostEqual(result.angles[2], math.pi / 2)
        self.assertEqual((result.linear, result.angular), ((0.3, 0.0, 0.0), (0.0, 0.0, 0.1)))
        self.assertAlmostEqual(result.stamp, 5.25)

    def test_order_of_the_angles(self):
        """R = Rz(yaw) * Ry(pitch) * Rx(roll), checked with the rotation of the axes."""
        generator = random.Random(2)
        for _ in range(20):
            roll, pitch, yaw = (generator.uniform(-1.4, 1.4) for _ in range(3))
            turn = (0.0, 0.0, 0.0, 1.0)
            for axis, angle in ((2, yaw), (1, pitch), (0, roll)):
                step = [0.0, 0.0, 0.0, math.cos(angle / 2)]
                step[axis] = math.sin(angle / 2)
                ax, ay, az, aw = turn
                bx, by, bz, bw = step
                turn = (aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw,
                        aw * bw - ax * bx - ay * by - az * bz)
            angles = pose_from_odometry(odometry(turn=turn)).angles
            for found, wanted in zip(angles, (roll, pitch, yaw)):
                self.assertAlmostEqual(found, wanted, places=9)

    def test_broken_messages(self):
        for changes in ({'position': (math.nan, 0.0, 0.0)}, {'turn': (0.0, 0.0, 0.0, 0.0)},
                        {'linear': (math.inf, 0.0, 0.0)}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                pose_from_odometry(odometry(**changes))


class TestPoseBuffer(unittest.TestCase):
    """The pose that belongs to an image."""

    def test_nearest(self):
        buffer = PoseBuffer(duration=1.0)
        self.assertIsNone(buffer.nearest(0.0))
        self.assertIsNone(buffer.newest)
        for step in range(200):
            buffer.add(pose(10.0 + 0.02 * step, x=float(step)))
        self.assertAlmostEqual(buffer.newest.position[0], 199.0)
        self.assertAlmostEqual(buffer.nearest(13.905).position[0], 195.0)
        self.assertAlmostEqual(buffer.nearest(99.0).position[0], 199.0)
        self.assertGreaterEqual(buffer.nearest(0.0).stamp, 12.95, 'old poses are gone')

    def test_clock_that_starts_again(self):
        buffer = PoseBuffer()
        buffer.add(pose(100.0, x=1.0))
        buffer.add(pose(3.0, x=2.0))
        self.assertAlmostEqual(buffer.nearest(100.0).position[0], 2.0)


class TestSpacingRule(unittest.TestCase):
    """When the next sample is due."""

    def run_time(self, interval, period, jitter=0.0, duration=20.0):
        """Return the times of the samples for images that arrive with this period [s]."""
        generator = random.Random(3)
        rule = SpacingRule(SPACING_TIME, interval, 1.0)
        taken = []
        for index in range(round(duration / period)):
            stamp = 100.0 + index * period + generator.uniform(-jitter, jitter)
            if rule.due(stamp):
                rule.taken(stamp)
                taken.append(stamp)
        return taken

    def test_time(self):
        taken = self.run_time(interval=1.0, period=0.1)
        self.assertEqual(len(taken), 20)
        self.assertAlmostEqual(taken[1] - taken[0], 1.0, delta=0.001)

    def test_interval_equal_to_the_image_period(self):
        """Images that arrive a little early must not be skipped."""
        self.assertEqual(len(self.run_time(0.1, 0.1, jitter=0.008)), 200)
        self.assertGreaterEqual(len(self.run_time(0.1, 0.1, jitter=0.016)), 185)

    def test_mean_spacing_does_not_drift(self):
        taken = self.run_time(interval=0.25, period=0.1, jitter=0.01, duration=60.0)
        self.assertAlmostEqual((taken[-1] - taken[0]) / (len(taken) - 1), 0.25, delta=0.01)

    def test_pause_does_not_cause_a_burst(self):
        rule = SpacingRule(SPACING_TIME, 1.0, 1.0)
        rule.taken(0.0)
        self.assertTrue(rule.due(50.0))
        rule.taken(50.0)
        self.assertFalse(rule.due(50.5))
        self.assertTrue(rule.due(51.0))

    def test_clock_that_starts_again(self):
        rule = SpacingRule(SPACING_TIME, 1.0, 1.0)
        rule.taken(1000.0)
        self.assertTrue(rule.due(2.0))

    def test_distance(self):
        rule = SpacingRule(SPACING_DISTANCE, 1.0, 0.25)
        taken = []
        for step in range(1001):  # 0.3 m/s, 50 poses per second, 6 m
            x = 0.006 * step
            rule.move((x, 0.0, 5.0))
            if step % 5 == 0 and rule.due(0.02 * step):
                rule.taken(0.02 * step)
                taken.append(x)
        self.assertEqual(len(taken), 25)
        self.assertAlmostEqual((taken[-1] - taken[0]) / (len(taken) - 1), 0.25, delta=0.005)

    def test_vehicle_at_rest_gives_one_sample(self):
        rule = SpacingRule(SPACING_DISTANCE, 1.0, 0.25)
        count = 0
        for step in range(500):
            rule.move((1.0, 2.0, 3.0))
            if rule.due(0.1 * step):
                rule.taken(0.1 * step)
                count += 1
        self.assertEqual(count, 1)

    def test_travelled_way_counts_not_the_distance_from_the_start(self):
        rule = SpacingRule(SPACING_DISTANCE, 1.0, 10.0)
        for step in range(5):
            rule.move((0.5 * (step % 2), 0.0, 0.0))
        self.assertAlmostEqual(rule.travelled, 2.0)

    def test_reset_of_the_vehicle_is_no_way(self):
        rule = SpacingRule(SPACING_DISTANCE, 1.0, 0.25)
        rule.move((0.0, 0.0, 0.0))
        rule.move((80.0, 0.0, 0.0))
        rule.move((80.1, 0.0, 0.0))
        self.assertAlmostEqual(rule.travelled, 0.1)

    def test_restart_makes_a_sample_due(self):
        rule = SpacingRule(SPACING_DISTANCE, 1.0, 0.25)
        rule.taken(0.0)
        self.assertFalse(rule.due(1.0))
        rule.restart()
        self.assertTrue(rule.due(1.0))

    def test_wrong_settings(self):
        for arguments in (('often', 1.0, 1.0), (SPACING_TIME, 0.0, 1.0),
                          (SPACING_DISTANCE, 1.0, -0.1)):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                SpacingRule(*arguments)


class TestPoseLog(unittest.TestCase):
    """The files of a session."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name) / 'sessions' / 'test_1'

    def log(self):
        return PoseLog(self.folder, 'test_1', {'water': 'coastal', 'note': 'nước đục'})

    def test_nothing_is_written_before_the_first_sample(self):
        self.log()
        self.assertFalse(self.folder.exists())

    def test_files(self):
        log = self.log()
        first = pose_from_odometry(odometry())
        self.assertEqual(log.append(first, {'trigger': 'single', 'camera_frame': 12}, b'data'),
                         'test_1_000001')
        self.assertEqual(log.append(pose(6.5), {'trigger': 'continuous'}), 'test_1_000002')
        header, rows = read(self.folder / 'poses.csv')
        self.assertEqual(','.join(header),
                         'sample_id,x,y,z,roll,pitch,yaw,u,v,w,p,q,r,stamp')
        self.assertEqual(rows[0], ['test_1_000001', '1', '2', '3', '0', '0', '0', '0.3', '0', '0',
                                   '0', '0', '0.1', '5.250000000'])
        header, rows = read(self.folder / 'samples.csv')
        self.assertEqual(tuple(header), SAMPLE_COLUMNS)
        self.assertEqual(rows[0][:4],
                         ['test_1_000001', 'single', 'preview/test_1_000001.jpg', '12'])
        self.assertEqual(rows[1][2], '', 'no image')
        self.assertEqual((self.folder / 'preview' / 'test_1_000001.jpg').read_bytes(), b'data')
        about = yaml.safe_load((self.folder / 'session.yaml').read_text(encoding='utf-8'))
        self.assertEqual(about, {'water': 'coastal', 'note': 'nước đục'})
        self.assertNotIn(b'\r', (self.folder / 'poses.csv').read_bytes())

    def test_stamp_keeps_all_digits(self):
        self.log().append(VehiclePose(1798650000, 1, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                                      (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), {})
        self.assertEqual(read(self.folder / 'poses.csv')[1][0][-1], '1798650000.000000001')

    def test_session_is_continued(self):
        first = self.log()
        for _ in range(3):
            first.append(pose(1.0), {})
        again = self.log()
        self.assertEqual(again.count, 3)
        self.assertEqual(again.append(pose(2.0), {}), 'test_1_000004')
        self.assertEqual(len(read(self.folder / 'poses.csv')[1]), 4)

    def test_missing_parts_of_a_session_are_created_again(self):
        self.log().append(pose(1.0), {}, b'data')
        (self.folder / 'samples.csv').unlink()
        (self.folder / 'preview' / 'test_1_000001.jpg').unlink()
        (self.folder / 'preview').rmdir()
        self.log().append(pose(2.0), {}, b'data')
        header, rows = read(self.folder / 'samples.csv')
        self.assertEqual((tuple(header), rows[0][0]), (SAMPLE_COLUMNS, 'test_1_000002'))
        self.assertEqual(len(read(self.folder / 'poses.csv')[1]), 2)

    def test_file_of_another_kind_is_not_touched(self):
        self.folder.mkdir(parents=True)
        path = self.folder / 'poses.csv'
        for content, text in ((b'x,y,z\n1,2,3\n', 'other columns'),
                              (','.join(POSE_COLUMNS).encode() + b'\ntest_1_000001,1',
                               'middle of a line')):
            path.write_bytes(content)
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, text):
                self.log()
            self.assertEqual(path.read_bytes(), content)

    def test_session_name(self):
        for name in ('', 'a b', '../x', 'x/y', 'é'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                PoseLog(self.folder, name, {})


if __name__ == '__main__':
    unittest.main()
