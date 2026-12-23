"""
Test templates for the modules the student writes.

All classes are skipped.  When a module is written: remove its `@unittest.skip` line and add your
own tests.  The checks describe what every correct implementation does; they do not say how.
"""

import math
import unittest

from auv_navigation.interfaces import GuidanceModule, GuidanceStatus, StateEstimate
from auv_navigation.mission_fsm import (
    is_allowed, MissionInputs, MissionLogic, MissionParameters, MissionState, MODES)
from auv_navigation.pipeline_following import PipelineFollowing, PipelineFollowingParameters
from auv_navigation.pipeline_search import PipelineSearch, PipelineSearchParameters
from auv_navigation.sensor_processing import SensorParameters, SensorProcessor
from auv_navigation.state_estimation import StateEstimator, StateEstimatorParameters
from auv_navigation.waypoint_navigation import WaypointGuidance, WaypointParameters
import fake_messages as fake
import numpy as np

START = 100.0
STEP = 0.05


def sensors_at(now, depth=5.0, altitude=2.0, rpy=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0)):
    """Return a snapshot in which every vehicle sensor has just sent a value without noise."""
    processor = SensorProcessor(SensorParameters())
    processor.on_imu(fake.imu(stamp=now, rpy=rpy), now)
    processor.on_pressure(fake.pressure(1025.0 * 9.81 * depth, stamp=now), now)
    processor.on_dvl(fake.dvl(velocity, altitude=altitude, stamp=now), now)
    processor.on_altitude(fake.altitude(altitude, stamp=now), now)
    return processor.snapshot(now)


def estimate_at(now, position=(0.0, 0.0, 5.0)):
    """Return the estimate of a level vehicle at rest that heads north."""
    return StateEstimate(now, np.array(position, dtype=float), np.array([0.0, 0.0, 0.0, 1.0]),
                         np.zeros(3), np.zeros(3), 0.01 * np.eye(6), 0.01 * np.eye(6))


@unittest.skip('TODO(student): remove this line when StateEstimator is written')
class TestStateEstimator(unittest.TestCase):
    """Properties of the state estimator."""

    def setUp(self):
        self.estimator = StateEstimator(StateEstimatorParameters())
        self.estimator.reset()

    def feed(self, seconds, start=START, **values):
        """Send samples for some seconds; return the time of the last one."""
        now = start
        while now < start + seconds:
            now += STEP
            sample = sensors_at(now, **values)
            self.estimator.add_imu(sample.imu)
            self.estimator.add_pressure(sample.pressure)
            self.estimator.add_dvl(sample.dvl)
            self.estimator.add_altitude(sample.altitude)
        return now

    def test_no_estimate_without_samples(self):
        """Nothing is known before the first measurement."""
        self.assertIsNone(self.estimator.estimate(START))

    def test_vehicle_at_rest(self):
        """Constant measurements give a constant state."""
        estimate = self.estimator.estimate(self.feed(10.0, rpy=(0.0, 0.0, 1.0)))
        estimate.check()
        self.assertAlmostEqual(estimate.position_ned[2], 5.0, delta=0.05)
        self.assertLess(float(np.linalg.norm(estimate.velocity_body)), 0.02)
        self.assertLess(float(np.linalg.norm(estimate.rates_body)), 0.02)

    def test_straight_run(self):
        """Ten seconds with 0.3 m/s to the east are 3 m in this direction."""
        estimate = self.estimator.estimate(
            self.feed(10.0, rpy=(0.0, 0.0, math.pi / 2), velocity=(0.3, 0.0, 0.0)))
        np.testing.assert_allclose(estimate.position_ned[:2], [0.0, 3.0], atol=0.2)

    def test_depth_of_the_hull_centre(self):
        """With the nose up the pressure sensor in the rear is deeper than the hull centre."""
        estimate = self.estimator.estimate(self.feed(10.0, rpy=(0.0, math.radians(30.0), 0.0)))
        self.assertLess(estimate.position_ned[2], 4.95)

    def test_lost_bottom_lock(self):
        """The estimate goes on, stays finite and becomes less certain."""
        before = self.estimator.estimate(self.feed(5.0))
        after = self.estimator.estimate(self.feed(20.0, start=START + 5.0, altitude=-1.0))
        after.check()
        self.assertGreater(after.pose_covariance[0, 0], before.pose_covariance[0, 0])

    def test_sensor_that_failed(self):
        """Decide what happens when the IMU or the pressure sensor is silent."""
        self.fail('write this test for your design')


@unittest.skip('TODO(student): remove this line when MissionLogic is written')
class TestMissionLogic(unittest.TestCase):
    """Properties of the mission logic."""

    def decide(self, state, mode='AUTO', **changes):
        """Ask a new object for one decision."""
        values = {'now': START, 'state': state, 'time_in_state': 1.0, 'mode': mode,
                  'sensors': sensors_at(START), 'estimate': estimate_at(START), 'guidance': None}
        values.update(changes)
        return MissionLogic(MissionParameters()).decide(MissionInputs(**values))

    def test_every_state_has_an_answer(self):
        """The wanted state is always allowed by the table."""
        for state in MissionState:
            for mode in MODES:
                decision = self.decide(state, mode)
                decision.check()
                self.assertTrue(is_allowed(state, decision.state), f'{state} -> {decision.state}')

    def test_end_states(self):
        """Nothing starts the vehicle again by itself."""
        for state in (MissionState.MISSION_COMPLETE, MissionState.ABORT_MISSION):
            decision = self.decide(state)
            self.assertIs(decision.state, state)
            self.assertIs(decision.guidance, GuidanceModule.NONE)

    def test_too_deep(self):
        """Decide how the mission reacts to its limits of depth, altitude and time."""
        self.fail('write this test for your design')

    def test_silent_sensors(self):
        """Decide how the mission reacts to missing data in every phase."""
        self.fail('write this test for your design')

    def test_pilot_takes_over(self):
        """Decide what happens to the mission when the mode is no longer AUTO."""
        self.fail('write this test for your design')


@unittest.skip('TODO(student): remove this line when PipelineSearch is written')
class TestPipelineSearch(unittest.TestCase):
    """Properties of the search."""

    def setUp(self):
        self.parameters = PipelineSearchParameters(time_limit_s=60.0)
        self.search = PipelineSearch(self.parameters)
        self.search.start(START, estimate_at(START))

    def test_speed_limit(self):
        """The command is finite and not faster than the parameter."""
        for index in range(200):
            now = START + STEP * index
            result = self.search.update(now, estimate_at(now), sensors_at(now))
            result.check()
            if result.command is not None:
                speed = math.hypot(result.command.surge, result.command.sway)
                self.assertLessEqual(speed, 1.01 * self.parameters.speed)

    def test_search_has_an_end(self):
        """A pipeline that is not there is not looked for all day."""
        now, status = START, GuidanceStatus.RUNNING
        while status is GuidanceStatus.RUNNING and now < START + 120.0:
            now += STEP
            status = self.search.update(now, estimate_at(now), sensors_at(now)).status
        self.assertIs(status, GuidanceStatus.FAILED)

    def test_pipeline_found(self):
        """Decide how many measurements are needed until the pipeline counts as found."""
        self.fail('write this test for your design')


@unittest.skip('TODO(student): remove this line when PipelineFollowing is written')
class TestPipelineFollowing(unittest.TestCase):
    """Properties of the guidance along the pipeline."""

    def setUp(self):
        self.parameters = PipelineFollowingParameters()
        self.following = PipelineFollowing(self.parameters)
        self.following.start(START, estimate_at(START))

    def sensors(self, now, position):
        """Return a snapshot with a pipeline at this place in the body frame."""
        processor = SensorProcessor(SensorParameters())
        processor.on_pipeline_pose(fake.pipeline_pose(position, stamp=now), now)
        processor.on_altitude(fake.altitude(2.0, stamp=now), now)
        return processor.snapshot(now)

    def test_limits_of_the_command(self):
        """The command stays inside the limits also when the pipeline is far to the side."""
        for side in (-5.0, 5.0):
            for index in range(100):
                now = START + STEP * index
                result = self.following.update(
                    now, estimate_at(now), self.sensors(now, (0.5, side, 1.5)))
                result.check()
                if result.command is not None:
                    self.assertLessEqual(abs(result.command.sway), self.parameters.max_sway)
                    self.assertLessEqual(abs(result.command.yaw_rate),
                                         self.parameters.max_yaw_rate)

    def test_lost_pipeline(self):
        """Decide how long the vehicle goes on without a measurement."""
        self.fail('write this test for your design')

    def test_too_close_to_the_bottom(self):
        """Decide what happens below the smallest altitude."""
        self.fail('write this test for your design')


@unittest.skip('TODO(student): remove this line when WaypointGuidance is written')
class TestWaypointGuidance(unittest.TestCase):
    """Properties of the waypoint guidance."""

    def test_empty_route(self):
        """Without waypoints there is nothing to do and no motion."""
        guidance = WaypointGuidance(WaypointParameters(), [])
        guidance.start(START, estimate_at(START))
        result = guidance.update(START, estimate_at(START), sensors_at(START))
        self.assertIsNot(result.status, GuidanceStatus.RUNNING)
        self.assertIsNone(result.command)

    def test_no_estimate(self):
        """Decide what happens while the position is not known."""
        self.fail('write this test for your design')

    def test_order_and_end_of_the_route(self):
        """Decide when a waypoint counts as reached, and test the whole route."""
        self.fail('write this test for your design')


if __name__ == '__main__':
    unittest.main()
