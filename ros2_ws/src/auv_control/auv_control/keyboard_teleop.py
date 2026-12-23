"""
Drive the vehicle with the keyboard of a terminal.

The node sends a wanted velocity to control_node and never touches the thrusters itself.  Start it
in its own terminal: ros2 run auv_control keyboard_teleop
"""

from __future__ import annotations

import os
import select
import sys
import time
from types import TracebackType
from typing import Any

from auv_control import teleop_logic as logic
from auv_control.controller_parameters import convert, number, numbers
from auv_control.ros_utils import (COMMAND, declare, init, LATCHED, unknown_parameters,
                                   wait_for_delivery)
from auv_control.safety import MODE_IDLE, MODE_MANUAL
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import TwistStamped
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Bool, Empty, String
from std_srvs.srv import SetBool

RESET_COMMAND = 'ros2 service call /auv/safety/reset std_srvs/srv/Trigger'


class Terminal:
    """Read single keys without echo; the old terminal settings always come back at the end."""

    def __enter__(self) -> Terminal:
        """Switch the terminal to single-key input."""
        import termios
        import tty
        self._termios: Any = termios
        self._fd = sys.stdin.fileno()
        self._saved = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None,
                 trace: TracebackType | None) -> None:
        """Restore the terminal, also after an exception."""
        self._termios.tcsetattr(self._fd, self._termios.TCSADRAIN, self._saved)
        print()

    def read(self, timeout: float) -> bytes | None:
        """Return the typed bytes, b'' after the timeout [s], None when the terminal is gone."""
        ready, _, _ = select.select([self._fd], [], [], timeout)
        if not ready:
            return b''
        try:
            return os.read(self._fd, 1024) or None
        except OSError:
            return None


class KeyboardTeleop(Node):
    """Publish mode, velocity command, emergency stop, light and recording requests."""

    def __init__(self) -> None:
        """Read the parameters and connect the topics."""
        super().__init__('keyboard_teleop')
        defaults = logic.TeleopSettings()
        self._settings = logic.TeleopSettings(
            speed_levels=tuple(numbers('speed_levels', declare(
                self, 'speed_levels', list(defaults.speed_levels), 'speeds of + and - [m/s]'))),
            start_level=convert('start_level', declare(
                self, 'start_level', defaults.start_level, 'index of the first speed'), 0),
            yaw_rate_per_speed=number('yaw_rate_per_speed', declare(
                self, 'yaw_rate_per_speed', defaults.yaw_rate_per_speed, 'rad/s for 1 m/s')),
            key_timeout=number('key_timeout_s', declare(
                self, 'key_timeout_s', defaults.key_timeout, 'time a motion key is active [s]')),
            observer_views=tuple(str(name) for name in declare(
                self, 'observer_views', list(defaults.observer_views), 'names sent by V')))
        self._frame = str(declare(self, 'base_frame', 'auv/base_link', 'frame of the command'))
        # control_node wants a command every 0.5 s and the mode every 2 s.
        self._command_period = 1.0 / number('command_rate_hz', declare(
            self, 'command_rate_hz', 20.0, 'rate of the velocity command [Hz]'), 5.0, 100.0)
        self._mode_period = 1.0 / number('mode_rate_hz', declare(
            self, 'mode_rate_hz', 5.0, 'rate of the mode message, the sign of life [Hz]'),
            1.0, 50.0)
        # A long delay would delay the emergency stop.
        self._reader = logic.KeyReader(number('escape_delay_s', declare(
            self, 'escape_delay_s', 0.05, 'time to tell Escape from an arrow key [s]'),
            0.01, 0.3))
        for name in unknown_parameters(self):
            self.get_logger().warning(f'parameter {name} does not exist: check the spelling')
        self._state = logic.TeleopState(level=self._settings.start_level)
        self._confirmation = logic.StopConfirmation()
        self._next_command = self._next_mode = 0.0
        self._warned = False
        self._vehicle = 'control_node: no status yet'
        self._vehicle_seen = -1e9

        self._mode_pub = self.create_publisher(String, '/auv/control/mode', LATCHED)
        self._command_pub = self.create_publisher(
            TwistStamped, '/auv/control/manual_command', COMMAND)
        self._estop_pub = self.create_publisher(Bool, '/auv/safety/estop', LATCHED)
        self._capture_pub = self.create_publisher(Empty, '/auv/dataset/capture_once', 10)
        self._recording_pub = self.create_publisher(Bool, '/auv/dataset/recording', LATCHED)
        self._view_pub = self.create_publisher(String, '/auv/ui/observer_view', LATCHED)
        self._lights = {side: self.create_client(SetBool, f'/auv/lights/{side}')
                        for side in ('left', 'right')}
        self.create_subscription(DiagnosticArray, '/auv/safety/status', self._on_status, 10)

    # ---------------------------------------------------------------- main loop
    def update(self, data: bytes, now: float) -> None:
        """
        Handle the typed bytes and send everything that is due.

        :param data: bytes from the terminal, b'' when nothing was typed.
        :param now: time.monotonic() [s].
        """
        for key in self._reader.read(data, now):
            self._state, action = logic.press(self._state, key, now, self._settings)
            self._carry_out(action)
        if now >= self._next_command:
            self._next_command = now + self._command_period
            if self._state.mode == MODE_MANUAL:
                self._send_velocity(logic.velocity(self._state, now, self._settings))
        if now >= self._next_mode:
            self._next_mode = now + self._mode_period
            self._mode_pub.publish(String(data=self._state.mode))
            if self._confirmation.requested and not self._confirmation.confirmed:
                self._estop_pub.publish(Bool(data=True))
            if not self._warned and self.count_publishers('/auv/control/mode') > 1:
                self._warned = True
                self._say('WARNING: another node sends /auv/control/mode too, close one of them')
            self._show(now)

    def close(self) -> None:
        """Leave the vehicle stopped: zero velocity, mode IDLE, recording off."""
        if not rclpy.ok():
            return  # nothing can be sent any more, the watchdogs of control_node stop the vehicle
        if self._confirmation.requested and not self._confirmation.confirmed:
            wait_for_delivery(self._estop_pub)
        self._send_velocity((0.0,) * 6)
        if self._state.recording:
            self._recording_pub.publish(Bool(data=False))
            wait_for_delivery(self._recording_pub)
        self._mode_pub.publish(String(data=MODE_IDLE))
        wait_for_delivery(self._mode_pub)

    # ---------------------------------------------------------------- actions
    def _carry_out(self, action: str) -> None:
        """Send the messages that belong to an action of the keyboard logic."""
        state = self._state
        if action == logic.ACTION_STOP:
            self._confirmation.request()
            self._estop_pub.publish(Bool(data=True))
            self._mode_pub.publish(String(data=state.mode))
            self._say('EMERGENCY STOP sent.  Release it in another terminal with:\n  '
                      + RESET_COMMAND)
        elif action == logic.ACTION_MODE:
            self._mode_pub.publish(String(data=state.mode))
            self._say(f'mode {state.mode}')
        elif action == logic.ACTION_REFUSED:
            self._say('AUTO is active: press M for MANUAL, or Esc for an emergency stop')
        elif action == logic.ACTION_LIGHTS:
            self._switch_lights(state.lights_on)
        elif action == logic.ACTION_CAPTURE:
            self._capture_pub.publish(Empty())
            self._say('sample requested' + self._missing(self._capture_pub))
        elif action == logic.ACTION_RECORD:
            self._recording_pub.publish(Bool(data=state.recording))
            self._say('recording ' + ('ON' if state.recording else 'OFF')
                      + self._missing(self._recording_pub))
        elif action == logic.ACTION_VIEW:
            view = self._settings.observer_views[state.view]
            self._view_pub.publish(String(data=view))
            self._say(f'observer view "{view}" requested.  The Stonefish window itself is moved '
                      'with the mouse.')

    def _switch_lights(self, on: bool) -> None:
        """Call both light services of the simulator."""
        for side, client in self._lights.items():
            if client.service_is_ready():
                client.call_async(SetBool.Request(data=on))
            else:
                self._say(f'light service /auv/lights/{side} is not available')
        self._say('lights ' + ('ON' if on else 'OFF') + ' requested')

    def _send_velocity(self, values: tuple[float, ...]) -> None:
        """Publish a wanted body velocity."""
        message = TwistStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = self._frame
        linear, angular = message.twist.linear, message.twist.angular
        linear.x, linear.y, linear.z, angular.x, angular.y, angular.z = values
        self._command_pub.publish(message)

    # ---------------------------------------------------------------- feedback
    def _on_status(self, message: DiagnosticArray) -> None:
        """Show the state of control_node and follow the emergency stop."""
        for status in message.status:
            if status.name != 'control_node':
                continue
            self._vehicle = status.message
            self._vehicle_seen = time.monotonic()
            active = any(item.key == 'estop_active' and item.value == 'true'
                         for item in status.values)
            if self._confirmation.on_status(active):
                self._estop_pub.publish(Bool(data=False))
                self._say('emergency stop released')

    @staticmethod
    def _missing(publisher: Any) -> str:
        """Return a warning when nobody listens."""
        return '' if publisher.get_subscription_count() else ', but no dataset_recorder is running'

    def _say(self, text: str) -> None:
        """Print a message above the status line."""
        print('\r\x1b[K' + text, flush=True)

    def _show(self, now: float) -> None:
        """Refresh the status line."""
        state = self._state
        speed = self._settings.speed_levels[state.level]
        vehicle = self._vehicle if now - self._vehicle_seen < 2.0 else 'control_node: no status'
        lights, recording = ('on' if value else 'off' for value in
                             (state.lights_on, state.recording))
        line = (f'[{state.mode}] speed {speed:.2f} m/s | lights {lights} | recording {recording}'
                f' | {vehicle}')
        width = max(20, os.get_terminal_size(sys.stdout.fileno()).columns - 1) \
            if sys.stdout.isatty() else 200
        print('\r\x1b[K' + line[:width], end='', flush=True)


def main(args: list[str] | None = None) -> int:
    """Run until Ctrl+C or until the terminal is closed; return 1 when a setting is wrong."""
    if not sys.stdin.isatty():
        print('keyboard_teleop needs a terminal of its own: ros2 run auv_control keyboard_teleop',
              file=sys.stderr)
        return 2
    stop = init(args)
    try:
        node = KeyboardTeleop()
    except ValueError as error:
        print(f'keyboard_teleop cannot start: {error}', file=sys.stderr)
        rclpy.try_shutdown()
        return 1
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    print('Keyboard control.  Switch a Vietnamese input method off: it changes the letters.\n'
          + logic.HELP)
    try:
        with Terminal() as terminal:
            while not stop.requested and rclpy.ok():
                data = terminal.read(0.02)
                if data is None:
                    break
                node.update(data, time.monotonic())
                executor.spin_once(timeout_sec=0.0)
    except ExternalShutdownException:
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
