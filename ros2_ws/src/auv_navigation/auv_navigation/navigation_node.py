"""
ROS 2 node of the navigation package.

The node connects the topics with the modules of this package and contains no algorithm itself:

- sensor messages -> SensorProcessor -> StateEstimator -> /auv/navigation/odometry,
- MissionLogic -> MissionStateMachine -> /auv/navigation/mission_state,
- guidance module chosen by the mission logic -> /auv/control/auto_command, only in mode AUTO,
- state of all inputs and modules -> /auv/navigation/status.

It also runs while the modules of the student are missing.  Then it publishes no estimate and no
command, and the mission state only shows the connection to the vehicle: DEPLOYMENT until every
vehicle sensor has been received, INITIALIZATION after that.

The true state of the vehicle, which only a simulator knows, is not an input of this node.
"""

from __future__ import annotations

import sys
from typing import Any

from auv_navigation.configuration import GROUPS
from auv_navigation.interfaces import (
    BODY_FRAME, GuidanceCommand, GuidanceModule, GuidanceResult, StateEstimate, WORLD_FRAME)
from auv_navigation.mission_fsm import (
    DESCRIPTIONS, MissionDecision, MissionInputs, MissionLogic, MissionState,
    MissionStateMachine, MODE_AUTO, MODE_IDLE, MODES)
from auv_navigation.node_support import (
    Level, load_parameters, ModuleGuard, StatusEntry, to_diagnostic_array)
from auv_navigation.pipeline_following import PipelineFollowing
from auv_navigation.pipeline_search import PipelineSearch
from auv_navigation.sensor_processing import SensorProcessor, SensorSnapshot
from auv_navigation.state_estimation import StateEstimator
from auv_navigation.waypoint_navigation import (
    load_waypoints, Waypoint, WaypointFileError, WaypointGuidance, WaypointParameters)
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import PolygonStamped, PoseWithCovarianceStamped, TwistStamped
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import FluidPressure, Imu, Range
from std_msgs.msg import String
from stonefish_ros2.msg import DVL

TOPIC_IMU = '/auv/sensors/imu'
TOPIC_PRESSURE = '/auv/sensors/pressure'
TOPIC_DVL = '/auv/sensors/dvl'
TOPIC_ALTITUDE = '/auv/sensors/altitude'
TOPIC_PIPELINE_POSE = '/auv/perception/pipeline_pose'
TOPIC_PIPELINE_CENTERLINE = '/auv/perception/pipeline_centerline'
TOPIC_MODE = '/auv/control/mode'
TOPIC_ODOMETRY = '/auv/navigation/odometry'
TOPIC_MISSION_STATE = '/auv/navigation/mission_state'
TOPIC_AUTO_COMMAND = '/auv/control/auto_command'
TOPIC_STATUS = '/auv/navigation/status'

SENSOR_QOS = QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT)
"""Works with reliable and with best-effort publishers; 50 samples are 0.5 s of IMU data."""
MODE_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                      durability=DurabilityPolicy.TRANSIENT_LOCAL)
"""A node that starts later still receives the last operating mode."""

ESTIMATOR = 'state_estimation'
MISSION = 'mission'


class NavigationNode(Node):
    """Connect sensors, estimator, mission logic and guidance."""

    def __init__(self, **options: Any) -> None:
        """
        Read the parameters, create the modules and connect the topics.

        :param options: passed on to rclpy.node.Node, used by tests to set parameters.
        """
        super().__init__('navigation_node', **options)
        settings = {group: load_parameters(self, group, cls) for group, cls in GROUPS.items()}
        self.settings = settings['']

        self.sensor_input = SensorProcessor(settings['sensors'])
        self.estimator = StateEstimator(settings[ESTIMATOR])
        self.mission_logic = MissionLogic(settings[MISSION])
        self.mission = MissionStateMachine(self.now())
        self.route_problem = ''
        route = self.load_route(settings['waypoint_navigation'])
        self.guidance_modules: dict[GuidanceModule, Any] = {
            GuidanceModule.PIPELINE_SEARCH: PipelineSearch(settings['pipeline_search']),
            GuidanceModule.PIPELINE_FOLLOWING: PipelineFollowing(settings['pipeline_following']),
            GuidanceModule.WAYPOINT_NAVIGATION: WaypointGuidance(
                settings['waypoint_navigation'], route)}

        self.modules = ModuleGuard(self.log_warning, self.log_error)
        estimator = self.estimator
        self.modules.register(
            ESTIMATOR, settings[ESTIMATOR].enabled, estimator.reset, estimator.add_imu,
            estimator.add_pressure, estimator.add_dvl, estimator.add_altitude, estimator.estimate)
        self.modules.register(MISSION, settings[MISSION].enabled, self.mission_logic.decide)
        for key, module in self.guidance_modules.items():
            self.modules.register(
                key.value, settings[key.value].enabled, module.start, module.update)

        self.requested_mode = MODE_IDLE
        self.mode_received: float | None = None
        self.unknown_mode = ''
        self.mode = MODE_IDLE
        self.active_guidance = GuidanceModule.NONE
        self.guidance_result: GuidanceResult | None = None
        self.refused: set[tuple[MissionState, MissionState]] = set()
        self.command_count = 0

        self.odometry_out = self.create_publisher(Odometry, TOPIC_ODOMETRY, 10)
        self.mission_out = self.create_publisher(String, TOPIC_MISSION_STATE, 10)
        self.command_out = self.create_publisher(TwistStamped, TOPIC_AUTO_COMMAND, 10)
        self.status_out = self.create_publisher(DiagnosticArray, TOPIC_STATUS, 10)

        self.create_subscription(Imu, TOPIC_IMU, self.on_imu, SENSOR_QOS)
        self.create_subscription(FluidPressure, TOPIC_PRESSURE, self.on_pressure, SENSOR_QOS)
        self.create_subscription(DVL, TOPIC_DVL, self.on_dvl, SENSOR_QOS)
        self.create_subscription(Range, TOPIC_ALTITUDE, self.on_altitude, SENSOR_QOS)
        self.create_subscription(PoseWithCovarianceStamped, TOPIC_PIPELINE_POSE,
                                 self.on_pipeline_pose, SENSOR_QOS)
        self.create_subscription(PolygonStamped, TOPIC_PIPELINE_CENTERLINE,
                                 self.on_pipeline_centerline, SENSOR_QOS)
        self.create_subscription(String, TOPIC_MODE, self.on_mode, MODE_QOS)

        self.get_logger().info(
            f'navigation_node started: {self.settings.rate_hz:g} Hz, {len(route)} waypoints, '
            f'still to be written: {", ".join(self.modules.unfinished()) or "nothing"}')
        self.modules.run(ESTIMATOR, self.estimator.reset)
        self.create_timer(1.0 / self.settings.rate_hz, self.on_step)
        self.create_timer(1.0 / self.settings.status_rate_hz, self.on_status)

    # ------------------------------------------------------------------------------------ helpers
    def now(self) -> float:
        """Return the ROS time in seconds, the clock of all stamps."""
        return self.get_clock().now().nanoseconds * 1e-9

    def log_warning(self, text: str) -> None:
        """Write a warning; rclpy wants a separate line of code for every severity."""
        self.get_logger().warning(text)

    def log_error(self, text: str) -> None:
        """Write an error."""
        self.get_logger().error(text)

    def load_route(self, parameters: WaypointParameters) -> list[Waypoint]:
        """Read the waypoint file; a mistake in it gives an empty route and an error message."""
        if not parameters.route_file:
            return []
        try:
            return load_waypoints(parameters.route_file, parameters)
        except WaypointFileError as error:
            self.route_problem = str(error)
            self.log_error(f'waypoint file is not used: {error}')
            return []

    def current_mode(self, now: float) -> str:
        """Return the operating mode; IDLE when none was received or the last one is too old."""
        if self.mode_received is None:
            return MODE_IDLE
        timeout = self.settings.mode_timeout_s
        if timeout > 0.0 and not -timeout <= now - self.mode_received <= timeout:
            return MODE_IDLE
        return self.requested_mode

    # -------------------------------------------------------------------------------------- input
    def on_imu(self, message: Imu) -> None:
        """Take an IMU message (about 100 Hz)."""
        sample = self.sensor_input.on_imu(message, self.now())
        if sample is not None:
            self.modules.run(ESTIMATOR, self.estimator.add_imu, sample)

    def on_pressure(self, message: FluidPressure) -> None:
        """Take a pressure message (about 20 Hz)."""
        sample = self.sensor_input.on_pressure(message, self.now())
        if sample is not None:
            self.modules.run(ESTIMATOR, self.estimator.add_pressure, sample)

    def on_dvl(self, message: DVL) -> None:
        """Take a DVL message (about 10 Hz)."""
        sample = self.sensor_input.on_dvl(message, self.now())
        if sample is not None:
            self.modules.run(ESTIMATOR, self.estimator.add_dvl, sample)

    def on_altitude(self, message: Range) -> None:
        """Take an altitude message (about 10 Hz)."""
        sample = self.sensor_input.on_altitude(message, self.now())
        if sample is not None:
            self.modules.run(ESTIMATOR, self.estimator.add_altitude, sample)

    def on_pipeline_pose(self, message: PoseWithCovarianceStamped) -> None:
        """Take the pose of the pipeline from auv_perception."""
        self.sensor_input.on_pipeline_pose(message, self.now())

    def on_pipeline_centerline(self, message: PolygonStamped) -> None:
        """Take the centre line of the pipeline from auv_perception."""
        self.sensor_input.on_pipeline_centerline(message, self.now())

    def on_mode(self, message: String) -> None:
        """Take the operating mode, which the operator repeats; an unknown text means IDLE."""
        self.mode_received = self.now()
        self.requested_mode = message.data.strip().upper()
        if self.requested_mode not in MODES:
            self.requested_mode = MODE_IDLE
            if message.data != self.unknown_mode:
                self.unknown_mode = message.data
                self.log_warning(f'unknown operating mode "{message.data}", IDLE is used')

    # --------------------------------------------------------------------------------------- step
    def on_step(self) -> None:
        """Run estimator output, mission logic and guidance once."""
        now = self.now()
        mode = self.current_mode(now)
        if mode != self.mode:
            silent = ' (the operator is silent)' if mode != self.requested_mode else ''
            self.get_logger().info(f'operating mode: {self.mode} -> {mode}{silent}')
            self.mode = mode
        sensors = self.sensor_input.snapshot(now)

        estimate = self.modules.call(ESTIMATOR, self.estimator.estimate, now,
                                     expect=StateEstimate)
        if estimate is not None:
            self.publish_estimate(estimate)

        decision = self.decide(now, mode, sensors, estimate)
        command = self.guide(now, mode, decision, sensors, estimate)
        if command is not None and mode == MODE_AUTO:
            self.publish_command(command)

    def decide(self, now: float, mode: str, sensors: SensorSnapshot,
               estimate: StateEstimate | None) -> MissionDecision:
        """Ask the mission logic and change the mission state when that is allowed."""
        decision = self.modules.call(MISSION, self.mission_logic.decide, MissionInputs(
            now=now, state=self.mission.state, time_in_state=self.mission.time_in_state(now),
            mode=mode, sensors=sensors, estimate=estimate, guidance=self.guidance_result),
            expect=MissionDecision)
        nothing = MissionDecision(self.mission.state)
        if decision is None:
            if not self.modules.is_available(MISSION):
                self.show_connection(now)
            return nothing
        previous = self.mission.state
        if not self.mission.request(decision.state, now, decision.reason):
            if (previous, decision.state) not in self.refused:
                self.refused.add((previous, decision.state))
                self.log_error(f'change of the mission state {previous.value} -> '
                               f'{decision.state.value} is not in the table and was refused')
            return nothing
        if self.mission.state is not previous:
            self.announce_state(previous, decision.reason)
        return decision

    def show_connection(self, now: float) -> None:
        """Leave DEPLOYMENT once all vehicle sensors are received (used without mission logic)."""
        if self.mission.state is MissionState.DEPLOYMENT and not self.sensor_input.missing(now):
            reason = 'all vehicle sensors are received'
            self.mission.request(MissionState.INITIALIZATION, now, reason)
            self.announce_state(MissionState.DEPLOYMENT, reason)

    def guide(self, now: float, mode: str, decision: MissionDecision, sensors: SensorSnapshot,
              estimate: StateEstimate | None) -> GuidanceCommand | None:
        """Run the wanted guidance module; it starts again whenever AUTO is switched on."""
        wanted = decision.guidance if mode == MODE_AUTO else GuidanceModule.NONE
        if wanted is not self.active_guidance:
            self.active_guidance = GuidanceModule.NONE
            self.guidance_result = None
            if wanted is not GuidanceModule.NONE:
                start = self.guidance_modules[wanted].start
                if not self.modules.run(wanted.value, start, now, estimate):
                    return None
                self.active_guidance = wanted
        if wanted is GuidanceModule.NONE:
            return decision.command
        self.guidance_result = self.modules.call(
            wanted.value, self.guidance_modules[wanted].update, now, estimate, sensors,
            expect=GuidanceResult)
        return None if self.guidance_result is None else self.guidance_result.command

    # ------------------------------------------------------------------------------------- output
    def announce_state(self, previous: MissionState, reason: str) -> None:
        """Write a change of the mission state to the log and publish it at once."""
        state = self.mission.state
        self.get_logger().info(f'mission state: {previous.value} -> {state.value}'
                               + (f' ({reason})' if reason else ''))
        self.mission_out.publish(String(data=state.value))

    def publish_estimate(self, estimate: StateEstimate) -> None:
        """Send a checked estimate: pose in world NED, velocities in the body frame."""
        message = Odometry()
        message.header.stamp = Time(nanoseconds=int(estimate.stamp * 1e9)).to_msg()
        message.header.frame_id = WORLD_FRAME
        message.child_frame_id = BODY_FRAME
        pose, twist = message.pose.pose, message.twist.twist
        pose.position.x, pose.position.y, pose.position.z = map(float, estimate.position_ned)
        (pose.orientation.x, pose.orientation.y,
         pose.orientation.z, pose.orientation.w) = map(float, estimate.orientation)
        twist.linear.x, twist.linear.y, twist.linear.z = map(float, estimate.velocity_body)
        twist.angular.x, twist.angular.y, twist.angular.z = map(float, estimate.rates_body)
        message.pose.covariance = np.asarray(
            estimate.pose_covariance, dtype=np.float64).reshape(36)
        message.twist.covariance = np.asarray(
            estimate.twist_covariance, dtype=np.float64).reshape(36)
        self.odometry_out.publish(message)

    def publish_command(self, command: GuidanceCommand) -> None:
        """Send a checked command: body frame FRD, m/s and rad/s."""
        message = TwistStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = BODY_FRAME
        linear, angular = message.twist.linear, message.twist.angular
        (linear.x, linear.y, linear.z,
         angular.x, angular.y, angular.z) = map(float, command.as_tuple())
        self.command_out.publish(message)
        self.command_count += 1

    def on_status(self) -> None:
        """Publish the mission state and the state of all inputs and modules."""
        now = self.now()
        state = self.mission.state
        self.mission_out.publish(String(data=state.value))
        entries = [StatusEntry('navigation/mission', Level.OK, state.value, {
            'meaning': DESCRIPTIONS[state],
            'time_in_state_s': f'{self.mission.time_in_state(now):.1f}',
            'refused_changes': len(self.refused),
            'mode': self.current_mode(now),
            'guidance': self.active_guidance.value,
            'guidance_detail': self.guidance_result.detail if self.guidance_result else '',
            'auto_commands_sent': self.command_count})]
        if self.route_problem:
            entries.append(StatusEntry('navigation/route', Level.ERROR, self.route_problem))
        entries += self.sensor_input.entries('navigation/input/', now)
        entries += self.modules.entries('navigation/module/')
        self.status_out.publish(to_diagnostic_array(entries, self.get_clock().now().to_msg()))


def main(args: list[str] | None = None) -> int:
    """Run the node until Ctrl+C; return 1 when a parameter is wrong."""
    rclpy.init(args=args)
    node = None
    try:
        node = NavigationNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        # rclpy raises RCLError when Ctrl+C closes the context while spin() builds its wait set
        if rclpy.ok():
            raise
    except ValueError as error:
        if node is not None:
            raise
        print(f'navigation_node cannot start: {error}', file=sys.stderr)
        return 1
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
