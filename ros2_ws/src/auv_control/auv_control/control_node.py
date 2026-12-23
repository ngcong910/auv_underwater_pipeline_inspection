"""
ROS 2 node between the command topics and the thrusters.

This node is the only publisher of /auv/thrusters/setpoints.  All decisions are made in
control_loop.py; settings are in config/controllers.yaml.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

from ament_index_python.packages import get_package_share_directory
from auv_control.attitude_controller import AttitudeController, AttitudeParameters
from auv_control.control_loop import (ControlLoop, ControlOutput, ControlSettings, LEVEL_ERROR,
                                      LEVEL_OK, LEVEL_WARN)
from auv_control.controller_parameters import convert, flatten, number, numbers, rebuild
from auv_control.depth_controller import DepthController, DepthParameters
from auv_control.ros_utils import (COMMAND, declare, init, LATCHED, unknown_parameters,
                                   wait_for_delivery)
from auv_control.safety import MODE_AUTO, MODE_MANUAL, MODE_TEST
from auv_control.thruster_allocation import ThrusterAllocation
from auv_control.vehicle_state import (ALTITUDE, DVL, IMU, NAVIGATION, PRESSURE,
                                       quaternion_to_euler, SOURCE_NAVIGATION, StateTracker)
from auv_control.velocity_controller import VelocityController, VelocityParameters
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import TwistStamped, WrenchStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import FluidPressure, Imu, Range
from std_msgs.msg import Bool, Float64MultiArray, String
from std_srvs.srv import Trigger
import yaml

SETPOINT_TOPIC = '/auv/thrusters/setpoints'

CONTROLLERS = {
    'attitude_controller': (AttitudeController, AttitudeParameters),
    'depth_controller': (DepthController, DepthParameters),
    'velocity_controller': (VelocityController, VelocityParameters),
}

LEVELS = {LEVEL_OK: DiagnosticStatus.OK, LEVEL_WARN: DiagnosticStatus.WARN,
          LEVEL_ERROR: DiagnosticStatus.ERROR}


class ControlNode(Node):
    """Translate between ROS messages and ControlLoop."""

    def __init__(self) -> None:
        """Read the parameters, connect the topics and start the timers."""
        super().__init__('control_node')
        # The simulator stops a thruster that gets no command for 0.5 s.
        rate = self._number('control_rate_hz', 50.0, 'rate of the thruster commands [Hz]',
                            5.0, 500.0)
        status_rate = self._number('status_rate_hz', 2.0, 'rate of /auv/safety/status [Hz]',
                                   0.2, 50.0)
        self._frame = self._text('base_frame', 'auv/base_link', 'frame id of /auv/control/wrench')
        self._density = self._number('water_density', 1025.0, 'for depth = p / (rho g) [kg/m^3]',
                                     500.0, 2000.0)
        self._gravity = self._number('gravity', 9.81, 'for depth = p / (rho g) [m/s^2]',
                                     9.0, 10.5)
        self._control = self._create_loop(1.0 / rate)

        self._setpoint_pub = self.create_publisher(Float64MultiArray, SETPOINT_TOPIC, COMMAND)
        self._wrench_pub = self.create_publisher(WrenchStamped, '/auv/control/wrench', 10)
        self._status_pub = self.create_publisher(DiagnosticArray, '/auv/safety/status', 10)
        self.create_subscription(String, '/auv/control/mode', self._on_mode, LATCHED)
        self.create_subscription(TwistStamped, '/auv/control/manual_command',
                                 lambda message: self._on_velocity(MODE_MANUAL, message), COMMAND)
        self.create_subscription(TwistStamped, '/auv/control/auto_command',
                                 lambda message: self._on_velocity(MODE_AUTO, message), COMMAND)
        self.create_subscription(WrenchStamped, '/auv/control/test_wrench',
                                 self._on_test_wrench, COMMAND)
        # Two subscriptions: the first gets a stop that was sent before this node started, the
        # second also hears publishers that do not offer transient local durability.
        self.create_subscription(Bool, '/auv/safety/estop', self._on_estop, LATCHED)
        self.create_subscription(Bool, '/auv/safety/estop', self._on_estop, COMMAND)
        self.create_service(Trigger, '/auv/safety/reset', self._on_reset)
        self._subscribe_feedback()
        self.create_timer(1.0 / rate, self._on_step)
        self.create_timer(1.0 / status_rate, self._on_status)
        names = ', '.join(self._control.allocation.names)
        self.get_logger().info(
            f'ready: {rate:g} Hz, thrusters {names}, '
            f'feedback from {self._control.tracker.source}; waiting for /auv/control/mode')
        for name in unknown_parameters(self):
            self.get_logger().warning(f'parameter {name} does not exist: check the spelling')
        if not any(self._control.settings.open_loop_gain):
            self.get_logger().warning('open_loop_gain is zero, a velocity command alone gives no '
                                      'thrust: was controllers.yaml passed with --params-file?')

    # ---------------------------------------------------------------- parameters
    def _number(self, name: str, default: float, description: str,
                lowest: float, highest: float) -> float:
        """Declare a parameter that is one number between two limits."""
        return number(name, declare(self, name, default, description), lowest, highest)

    def _numbers(self, name: str, default: Sequence[float], description: str) -> list[float]:
        """Declare a parameter that is a list of numbers, one per axis."""
        return numbers(name, declare(self, name, list(default), description), len(default))

    def _age(self, name: str, default: float) -> float:
        """Declare the largest accepted age of one kind of feedback [s]."""
        return self._number(name, default, 'an older value counts as missing [s]', 0.01, 10.0)

    def _text(self, name: str, default: str, description: str) -> str:
        """Declare a parameter that is a text."""
        return str(declare(self, name, default, description))

    def _create_loop(self, period: float) -> ControlLoop:
        """Build the control loop from the parameters."""
        path = self._text('thrusters_file', '', 'empty = config/thrusters.yaml of this package')
        if not path:
            path = str(Path(get_package_share_directory('auv_control')) / 'config'
                       / 'thrusters.yaml')
        axes = 'surge, sway, heave, roll, pitch, yaw'
        settings = ControlSettings(
            open_loop_gain=self._numbers('open_loop_gain', [0.0] * 6,
                                         f'{axes}: N per m/s, N m per rad/s'),
            max_velocity=self._numbers('max_velocity', [1.0] * 6, f'{axes}: m/s, rad/s'),
            max_wrench=self._numbers('max_wrench', [30.0, 30.0, 30.0, 5.0, 2.0, 8.0],
                                     f'{axes}: N, N m'),
            max_force_rate=self._number('max_force_rate', 60.0, 'per thruster [N/s]', 0.1, 1e5),
            command_timeout=self._number('command_timeout_s', 0.5, 'age of the command [s]',
                                         0.05, 10.0),
            mode_timeout=self._number('mode_timeout_s', 2.0, 'age of the mode, 0 = no limit [s]',
                                      0.0, 60.0),
            period=period)
        tracker = StateTracker(
            self._text('feedback_source', 'sensors', 'sensors or navigation'),
            {IMU: self._age('feedback_timeout_s.imu', 0.1),
             PRESSURE: self._age('feedback_timeout_s.pressure', 0.3),
             DVL: self._age('feedback_timeout_s.dvl', 0.5),
             ALTITUDE: self._age('feedback_timeout_s.altitude', 0.5),
             NAVIGATION: self._age('feedback_timeout_s.navigation', 0.3)})
        controllers: dict[str, Any] = {}
        for name, (controller, parameters) in CONTROLLERS.items():
            switch = f'{name}.enabled'
            enabled = convert(switch, declare(self, switch, False, 'use it or not'), False)
            defaults = parameters()
            values = {key: declare(self, key, value, 'see the dataclass in ' + name + '.py')
                      for key, value in flatten(defaults, name).items()}
            checked = rebuild(defaults, name, values)  # also when the controller is off
            controllers[name] = controller(checked) if enabled else None
        return ControlLoop(ThrusterAllocation.from_file(path), settings, tracker, controllers)

    def _subscribe_feedback(self) -> None:
        """Connect the feedback of the controllers; ground truth is never used here."""
        self.create_subscription(Range, '/auv/sensors/altitude', self._on_altitude,
                                 qos_profile_sensor_data)
        if self._control.tracker.source == SOURCE_NAVIGATION:
            self.create_subscription(Odometry, '/auv/navigation/odometry', self._on_navigation, 10)
            return
        self.create_subscription(Imu, '/auv/sensors/imu', self._on_imu, qos_profile_sensor_data)
        self.create_subscription(FluidPressure, '/auv/sensors/pressure', self._on_pressure,
                                 qos_profile_sensor_data)
        try:
            from stonefish_ros2.msg import DVL as DVLMessage
        except ImportError as error:
            self.get_logger().warning(f'no DVL velocity feedback, message type missing: {error}')
            return
        self.create_subscription(DVLMessage, '/auv/sensors/dvl', self._on_dvl,
                                 qos_profile_sensor_data)

    # ---------------------------------------------------------------- commands
    def _on_mode(self, message: String) -> None:
        """Take the operating mode."""
        self._control.set_mode(message.data, time.monotonic())

    def _on_velocity(self, mode: str, message: TwistStamped) -> None:
        """Take a wanted body velocity."""
        linear, angular = message.twist.linear, message.twist.angular
        self._control.set_command(
            mode, (linear.x, linear.y, linear.z, angular.x, angular.y, angular.z),
            time.monotonic())

    def _on_test_wrench(self, message: WrenchStamped) -> None:
        """Take a wrench of the axis test tool."""
        force, torque = message.wrench.force, message.wrench.torque
        self._control.set_command(
            MODE_TEST, (force.x, force.y, force.z, torque.x, torque.y, torque.z),
            time.monotonic())

    def _on_estop(self, message: Bool) -> None:
        """Stop at once; only the reset service releases the stop."""
        if message.data:
            self._control.trigger_stop('request on /auv/safety/estop')
            self._on_step()

    def _on_reset(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        """Answer the reset service."""
        response.success, response.message = self._control.reset_stop()
        return response

    # ---------------------------------------------------------------- feedback
    def _on_imu(self, message: Imu) -> None:
        """Take attitude and body rates; the IMU axes are the body axes."""
        rates, quaternion = message.angular_velocity, message.orientation
        angles = quaternion_to_euler(quaternion.x, quaternion.y, quaternion.z, quaternion.w)
        if message.orientation_covariance[0] < 0.0:  # REP 145: the sensor gives no orientation
            angles = (math.nan,) * 3
        self._control.tracker.set_imu(angles, (rates.x, rates.y, rates.z), time.monotonic())

    def _on_pressure(self, message: FluidPressure) -> None:
        """Convert the gauge pressure [Pa] to depth [m]."""
        self._control.tracker.set_depth(
            message.fluid_pressure / (self._density * self._gravity), time.monotonic())

    def _on_dvl(self, message: Any) -> None:
        """Take the DVL velocity; altitude < 0 means no bottom lock."""
        velocity = message.velocity
        self._control.tracker.set_dvl((velocity.x, velocity.y, velocity.z),
                                      message.altitude >= 0.0, time.monotonic())

    def _on_altitude(self, message: Range) -> None:
        """Take the height above the bottom; a negative range means that it is not seen."""
        self._control.tracker.set_altitude(message.range, time.monotonic())

    def _on_navigation(self, message: Odometry) -> None:
        """Take the estimate of the navigation node."""
        pose, twist = message.pose.pose, message.twist.twist
        quaternion = pose.orientation
        self._control.tracker.set_navigation(
            quaternion_to_euler(quaternion.x, quaternion.y, quaternion.z, quaternion.w),
            (twist.angular.x, twist.angular.y, twist.angular.z), pose.position.z,
            (twist.linear.x, twist.linear.y, twist.linear.z), time.monotonic())

    # ---------------------------------------------------------------- output
    def _on_step(self) -> None:
        """Run one control step and publish its result."""
        self._publish(self._control.step(time.monotonic()))
        for level, text in self._control.take_notes():
            if level == LEVEL_ERROR:
                self.get_logger().error(text)
            elif level == LEVEL_WARN:
                self.get_logger().warning(text)
            else:
                self.get_logger().info(text)

    def _publish(self, output: ControlOutput) -> None:
        """Publish the thruster commands and the wrench they stand for."""
        self._setpoint_pub.publish(Float64MultiArray(data=list(output.setpoints)))
        message = WrenchStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = self._frame
        force, torque = message.wrench.force, message.wrench.torque
        force.x, force.y, force.z, torque.x, torque.y, torque.z = output.wrench
        self._wrench_pub.publish(message)

    def _on_status(self) -> None:
        """Publish the state of the safety functions."""
        report = self._control.status(time.monotonic())
        publishers = self.count_publishers(SETPOINT_TOPIC)
        report.values['setpoint_publishers'] = str(publishers)
        if publishers > 1:
            report.level = LEVEL_ERROR
            report.message = f'{publishers} publishers on {SETPOINT_TOPIC}, only one is allowed'
            self.get_logger().error(report.message, once=True)
        status = DiagnosticStatus(
            level=LEVELS[report.level], name='control_node', message=report.message,
            hardware_id='auv',
            values=[KeyValue(key=key, value=value) for key, value in report.values.items()])
        message = DiagnosticArray(status=[status])
        message.header.stamp = self.get_clock().now().to_msg()
        self._status_pub.publish(message)

    def stop(self) -> None:
        """Send zeros and wait until they are delivered; called once before the node ends."""
        self._control.trigger_stop('control_node is shutting down')
        if rclpy.ok():  # otherwise nothing can be sent and the thruster watchdog has to do it
            self._publish(self._control.step(time.monotonic()))
            wait_for_delivery(self._setpoint_pub)


def main(args: list[str] | None = None) -> int:
    """Run the node until Ctrl+C or SIGTERM; return 1 when a setting is wrong."""
    stop = init(args)
    try:
        node = ControlNode()
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f'control_node cannot start: {error}', file=sys.stderr)
        rclpy.try_shutdown()
        return 1
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        while not stop.requested and rclpy.ok():
            executor.spin_once(timeout_sec=0.1)
    except ExternalShutdownException:
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.try_shutdown()
        stop.finish()
    return 0


if __name__ == '__main__':
    sys.exit(main())
