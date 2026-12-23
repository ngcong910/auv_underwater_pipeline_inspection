"""Tests of the judgement of the connection check."""

import unittest

from auv_bringup.topic_report import judge, judge_commands, report, Verdict

IMU = {'rate_hz': 100, 'required': True}
CAMERA = {'rate_hz': 10, 'required': False}


class TestJudge(unittest.TestCase):
    """One topic."""

    def test_good_rate(self):
        """The nominal rate and small losses are fine."""
        for rate in (100.0, 85.0, 101.0):
            self.assertTrue(judge('imu', IMU, 1, rate).ok)

    def test_slow_and_silent(self):
        """A topic that exists has to deliver, required or not."""
        for wanted in (IMU, CAMERA):
            self.assertFalse(judge('topic', wanted, 1, 0.5 * wanted['rate_hz']).ok)
            self.assertFalse(judge('topic', wanted, 1, 0.0).ok)

    def test_missing(self):
        """Only required topics may not be missing."""
        self.assertFalse(judge('imu', IMU, 0, 0.0).ok)
        self.assertTrue(judge('camera', CAMERA, 0, 0.0).ok)


class TestCommands(unittest.TestCase):
    """The command input of the simulator."""

    def test_cases(self):
        """The simulator must listen, and at most one node may talk."""
        self.assertTrue(judge_commands(1, 0).ok)
        self.assertTrue(judge_commands(1, 1).ok)
        self.assertFalse(judge_commands(0, 1).ok)
        self.assertFalse(judge_commands(1, 2).ok)


class TestReport(unittest.TestCase):
    """The printed table."""

    def test_summary(self):
        """The last line tells whether everything is connected."""
        good, bad = Verdict('a', 'ok', True), Verdict('bbb', 'MISSING', False)
        self.assertEqual(report([good]).splitlines()[-1], 'simulator and ROS 2 are connected')
        self.assertEqual(report([good, bad]).splitlines(), ['a    ok', 'bbb  MISSING',
                                                            '1 problem(s)'])


if __name__ == '__main__':
    unittest.main()
