"""Test of the running node: needs ROS 2 with the message packages, otherwise it is skipped."""

import importlib.util
import math
import os
from pathlib import Path
import time
import unittest

HAVE_ROS = importlib.util.find_spec('rclpy') is not None
if HAVE_ROS:  # an import error after this point is a real failure and must be seen
    from auv_navigation import navigation_node
    from auv_navigation.interfaces import (
        GuidanceCommand, GuidanceModule, GuidanceResult, GuidanceStatus, StateEstimate)
    from auv_navigation.mission_fsm import MissionDecision, MissionState
    from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
    from geometry_msgs.msg import PolygonStamped, PoseWithCovarianceStamped, TwistStamped
    from nav_msgs.msg import Odometry
    import numpy as np
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import FluidPressure, Imu, Range
    from std_msgs.msg import String
    from stonefish_ros2.msg import DVL

CONFIG = Path(__file__).resolve().parents[1] / 'config'


def setUpModule():
    """Use an own ROS domain: tests that run in parallel and a simulator must not interfere."""
    os.environ['ROS_DOMAIN_ID'] = '71'
    os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'


class FixedEstimator:
    """Stands in for the module of the student and always returns the same state."""

    def __init__(self):
        self.samples = {'imu': 0, 'pressure': 0, 'dvl': 0, 'altitude': 0}

    def add_imu(self, sample):
        self.samples['imu'] += 1

    def add_pressure(self, sample):
        self.samples['pressure'] += 1

    def add_dvl(self, sample):
        self.samples['dvl'] += 1

    def add_altitude(self, sample):
        self.samples['altitude'] += 1

    def estimate(self, stamp):
        return StateEstimate(
            stamp=stamp, position_ned=np.array([1.0, 2.0, 3.0]),
            orientation=np.array([0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)]),
            velocity_body=np.array([0.3, 0.0, -0.1]), rates_body=np.array([0.0, 0.0, 0.2]),
            pose_covariance=0.01 * np.eye(6), twist_covariance=0.02 * np.eye(6))


class FixedLogic:
    """Returns the decision that the test has written into it."""

    def __init__(self, decision):
        self.decision = decision
        self.inputs = None

    def decide(self, inputs):
        self.inputs = inputs
        return self.decision


class FixedGuidance:
    """Counts its calls and returns a constant command."""

    def __init__(self):
        self.starts = 0
        self.updates = 0

    def start(self, now, estimate):
        self.starts += 1

    def update(self, now, estimate, sensors):
        self.updates += 1
        return GuidanceResult(GuidanceStatus.RUNNING, GuidanceCommand(surge=0.2, yaw_rate=-0.1),
                              'test')


@unittest.skipUnless(HAVE_ROS, 'ROS 2 (rclpy) is not installed')
class TestNavigationNode(unittest.TestCase):
    """Behaviour seen from the outside, through topics."""

    def setUp(self):
        rclpy.init(args=['--ros-args', '--params-file', str(CONFIG / 'navigation.yaml')])
        self.node = navigation_node.NavigationNode()
        self.probe = Node('navigation_probe')
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        create = self.probe.create_publisher
        self.imu = create(Imu, '/auv/sensors/imu', 100)
        self.pressure = create(FluidPressure, '/auv/sensors/pressure', 20)
        self.dvl = create(DVL, '/auv/sensors/dvl', 10)
        self.altitude = create(Range, '/auv/sensors/altitude', 10)
        self.mode = create(String, '/auv/control/mode', latched)
        self.pipeline_pose = create(PoseWithCovarianceStamped, '/auv/perception/pipeline_pose', 10)
        self.centerline = create(PolygonStamped, '/auv/perception/pipeline_centerline', 10)
        self.received = {}
        for message_type, topic in ((Odometry, '/auv/navigation/odometry'),
                                    (String, '/auv/navigation/mission_state'),
                                    (TwistStamped, '/auv/control/auto_command'),
                                    (DiagnosticArray, '/auv/navigation/status')):
            self.received[topic] = []
            self.probe.create_subscription(
                message_type, topic, self.received[topic].append, 50)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.executor.add_node(self.probe)
        self.wanted_mode = None

    def tearDown(self):
        self.executor.shutdown()
        self.node.destroy_node()
        self.probe.destroy_node()
        rclpy.shutdown()

    def send_sensors(self, altitude=2.0):
        """Send one message of every vehicle sensor and repeat the operating mode."""
        stamp = self.probe.get_clock().now().to_msg()
        imu, pressure, dvl, distance = Imu(), FluidPressure(), DVL(), Range()
        for message in (imu, pressure, dvl, distance):
            message.header.stamp = stamp
        imu.linear_acceleration.z = -9.81
        pressure.fluid_pressure = 5.0e4
        dvl.altitude = altitude
        distance.range, distance.min_range, distance.max_range = altitude, 0.05, 50.0
        self.imu.publish(imu)
        self.pressure.publish(pressure)
        self.dvl.publish(dvl)
        self.altitude.publish(distance)
        if self.wanted_mode is not None:
            self.mode.publish(String(data=self.wanted_mode))

    def spin_until(self, condition, seconds=10.0, sensors=True):
        """Run both nodes until the condition holds; return whether it did."""
        end = time.monotonic() + seconds
        following = 0.0
        while time.monotonic() < end:
            if sensors and time.monotonic() >= following:
                following = time.monotonic() + 0.05
                self.send_sensors()
            self.executor.spin_once(timeout_sec=0.01)
            if condition():
                return True
        return False

    def states(self):
        return [message.data for message in self.received['/auv/navigation/mission_state']]

    def status(self):
        """Return the newest status entries by name."""
        messages = self.received['/auv/navigation/status']
        return {entry.name: entry for entry in messages[-1].status} if messages else {}

    def clear(self):
        for messages in self.received.values():
            messages.clear()

    def test_runs_although_nothing_is_written(self):
        self.assertTrue(self.spin_until(lambda: 'DEPLOYMENT' in self.states(), sensors=False))
        self.wanted_mode = 'AUTO'
        self.assertTrue(self.spin_until(lambda: 'INITIALIZATION' in self.states()))
        self.assertTrue(self.spin_until(
            lambda: 'navigation/input/imu' in self.status()
            and self.status()['navigation/input/imu'].level == DiagnosticStatus.OK))
        self.spin_until(lambda: False, seconds=1.0)
        self.assertEqual(self.states()[-1], 'INITIALIZATION')
        self.assertEqual(self.received['/auv/navigation/odometry'], [], 'no invented estimate')
        self.assertEqual(self.received['/auv/control/auto_command'], [], 'no invented command')
        entries = self.status()
        for module in ('state_estimation', 'mission', 'pipeline_search', 'pipeline_following',
                       'waypoint_navigation'):
            entry = entries[f'navigation/module/{module}']
            self.assertEqual(entry.level, DiagnosticStatus.WARN, module)
            self.assertIn('not implemented', entry.message)

    def topics_of_node(self, query):
        """Return the /auv topics that the node subscribes to or publishes."""
        try:
            return {name for name, _ in query('navigation_node', '/') if name.startswith('/auv/')}
        except RuntimeError:  # the middleware has not discovered the node yet
            return set()

    def test_uses_only_the_topics_of_the_vehicle(self):
        inputs = {
            '/auv/sensors/imu', '/auv/sensors/pressure', '/auv/sensors/dvl',
            '/auv/sensors/altitude', '/auv/perception/pipeline_pose',
            '/auv/perception/pipeline_centerline', '/auv/control/mode'}
        outputs = {
            '/auv/navigation/odometry', '/auv/navigation/mission_state',
            '/auv/control/auto_command', '/auv/navigation/status'}
        subscribers = self.probe.get_subscriber_names_and_types_by_node
        publishers = self.probe.get_publisher_names_and_types_by_node
        self.spin_until(lambda: self.topics_of_node(subscribers) >= inputs
                        and self.topics_of_node(publishers) >= outputs)
        self.assertEqual(self.topics_of_node(subscribers), inputs)
        self.assertEqual(self.topics_of_node(publishers), outputs)

    def test_estimate_is_published(self):
        self.node.estimator = FixedEstimator()
        topic = '/auv/navigation/odometry'
        self.assertTrue(self.spin_until(lambda: len(self.received[topic]) >= 3
                                        and min(self.node.estimator.samples.values()) > 0))
        message = self.received[topic][-1]
        self.assertEqual((message.header.frame_id, message.child_frame_id),
                         ('world_ned', 'auv/base_link'))
        self.assertAlmostEqual(message.pose.pose.position.z, 3.0)
        self.assertAlmostEqual(message.pose.pose.orientation.z, math.sqrt(0.5))
        self.assertAlmostEqual(message.twist.twist.linear.x, 0.3)
        self.assertAlmostEqual(message.twist.twist.angular.z, 0.2)
        self.assertAlmostEqual(message.pose.covariance[7], 0.01)
        self.assertGreater(message.header.stamp.sec, 0)

    def test_guidance_runs_only_in_auto(self):
        guidance = FixedGuidance()
        self.node.guidance_modules[GuidanceModule.PIPELINE_SEARCH] = guidance
        self.node.mission_logic = FixedLogic(MissionDecision(
            MissionState.DEPLOYMENT, GuidanceModule.PIPELINE_SEARCH))
        topic = '/auv/control/auto_command'
        self.wanted_mode = 'MANUAL'
        self.spin_until(lambda: False, seconds=0.7)
        self.assertEqual((guidance.starts, len(self.received[topic])), (0, 0))

        self.wanted_mode = 'AUTO'
        self.assertTrue(self.spin_until(lambda: len(self.received[topic]) >= 3))
        self.assertEqual(guidance.starts, 1)
        message = self.received[topic][-1]
        self.assertEqual(message.header.frame_id, 'auv/base_link')
        self.assertAlmostEqual(message.twist.linear.x, 0.2)
        self.assertAlmostEqual(message.twist.angular.z, -0.1)
        self.assertEqual(self.node.mission_logic.inputs.mode, 'AUTO')
        self.assertIs(self.node.mission_logic.inputs.guidance.status, GuidanceStatus.RUNNING)

        self.wanted_mode = 'MANUAL'
        self.assertTrue(self.spin_until(lambda: self.node.mode == 'MANUAL'))
        self.spin_until(lambda: False, seconds=0.3)
        self.clear()
        self.spin_until(lambda: False, seconds=0.7)
        self.assertEqual(self.received[topic], [], 'the pilot has taken over')
        self.wanted_mode = 'AUTO'
        self.assertTrue(self.spin_until(lambda: guidance.starts == 2), 'started again')

    def test_silent_operator_means_idle(self):
        self.node.mission_logic = FixedLogic(MissionDecision(
            MissionState.DEPLOYMENT, command=GuidanceCommand(heave=0.1)))
        topic = '/auv/control/auto_command'
        self.wanted_mode = 'AUTO'
        self.assertTrue(self.spin_until(lambda: len(self.received[topic]) >= 3))
        self.assertAlmostEqual(self.received[topic][-1].twist.linear.z, 0.1)
        self.wanted_mode = None
        self.assertTrue(self.spin_until(lambda: self.node.mode == 'IDLE'))
        self.clear()
        self.spin_until(lambda: False, seconds=0.7)
        self.assertEqual(self.received[topic], [], 'same rule as in the control node')

    def test_unknown_mode_means_idle(self):
        self.wanted_mode = 'AUTO'
        self.assertTrue(self.spin_until(lambda: self.node.mode == 'AUTO'))
        self.wanted_mode = 'WARP'
        self.assertTrue(self.spin_until(lambda: self.node.mode == 'IDLE'))

    def test_forbidden_change_is_refused(self):
        logic = FixedLogic(MissionDecision(
            MissionState.PIPELINE_FOLLOW, command=GuidanceCommand(surge=0.3)))
        self.node.mission_logic = logic
        self.wanted_mode = 'AUTO'
        self.spin_until(lambda: False, seconds=0.7)
        self.assertIs(self.node.mission.state, MissionState.DEPLOYMENT)
        self.assertEqual(self.received['/auv/control/auto_command'], [])
        logic.decision = MissionDecision(MissionState.INITIALIZATION, reason='test')
        self.assertTrue(self.spin_until(lambda: 'INITIALIZATION' in self.states()))

    def test_bug_in_a_module_does_not_stop_the_node(self):
        self.node.mission_logic = FixedLogic('no decision at all')
        self.node.estimator.estimate = lambda stamp: 1 / 0
        self.assertTrue(self.spin_until(
            lambda: 'navigation/module/mission' in self.status()
            and self.status()['navigation/module/mission'].level == DiagnosticStatus.ERROR))
        entries = self.status()
        self.assertIn('expected MissionDecision', entries['navigation/module/mission'].message)
        self.assertIn('ZeroDivisionError', entries['navigation/module/state_estimation'].message)
        self.assertEqual(self.received['/auv/navigation/odometry'], [])

    def test_pipeline_measurements_arrive(self):
        self.node.mission_logic = FixedLogic(MissionDecision(MissionState.DEPLOYMENT))

        def usable():
            pose, line = PoseWithCovarianceStamped(), PolygonStamped()
            pose.header.stamp = line.header.stamp = self.probe.get_clock().now().to_msg()
            pose.pose.pose.position.x = 1.25
            self.pipeline_pose.publish(pose)
            self.centerline.publish(line)
            inputs = self.node.mission_logic.inputs
            return inputs is not None and inputs.sensors.usable('pipeline_pose')

        self.assertTrue(self.spin_until(usable))
        sensors = self.node.mission_logic.inputs.sensors
        self.assertAlmostEqual(sensors.pipeline_pose.position[0], 1.25)
        self.assertFalse(sensors.usable('pipeline_centerline'), 'an empty line is not usable')


@unittest.skipUnless(HAVE_ROS, 'ROS 2 (rclpy) is not installed')
class TestStart(unittest.TestCase):
    """Start with special parameters."""

    def test_wrong_parameter_ends_the_program_with_a_message(self):
        self.assertEqual(navigation_node.main(['--ros-args', '-p', 'rate_hz:=0.0']), 1)
        self.assertFalse(rclpy.ok())

    def test_integer_for_a_decimal_number(self):
        rclpy.init(args=['--ros-args', '-p', 'rate_hz:=10', '-p', 'sensors.gravity:=10'])
        try:
            node = navigation_node.NavigationNode()
            self.assertEqual(node.settings.rate_hz, 10.0)
            self.assertEqual(node.sensor_input.parameters.gravity, 10.0)
            node.destroy_node()
        finally:
            rclpy.shutdown()

    def test_route_file(self):
        for name, count in ((str(CONFIG / 'waypoints_example.csv'), 4), ('/missing.csv', 0)):
            rclpy.init(args=['--ros-args', '-p', f'waypoint_navigation.route_file:={name}'])
            try:
                node = navigation_node.NavigationNode()
                guidance = node.guidance_modules[GuidanceModule.WAYPOINT_NAVIGATION]
                self.assertEqual(len(guidance.route), count)
                self.assertEqual(bool(node.route_problem), count == 0)
                node.destroy_node()
            finally:
                rclpy.shutdown()


if __name__ == '__main__':
    unittest.main()
