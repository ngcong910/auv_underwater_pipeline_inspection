"""Helpers shared by the nodes of this package."""

from __future__ import annotations

import signal
from typing import Any

from rcl_interfaces.msg import ParameterDescriptor
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.publisher import Publisher
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions

LATCHED = QoSProfile(
    depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
"""Reliable and transient local: a subscriber that starts later still gets the last message."""

COMMAND = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
"""Reliable, newest message only.  The simulator refuses best-effort thruster commands."""


class StopRequest:
    """
    Turn Ctrl+C, SIGTERM and a closed terminal into a flag.

    The default handlers of rclpy shut the context down at once, and after that nothing can be
    published any more.  A node that drives thrusters has to send zeros first.
    """

    def __init__(self) -> None:
        """Install the handlers; call it from the main thread, after `init`."""
        self.requested = False
        for name in ('SIGINT', 'SIGTERM', 'SIGHUP'):
            number = getattr(signal, name, None)
            if number is not None:
                signal.signal(number, self._on_signal)

    def _on_signal(self, number: int, frame: object) -> None:
        """Remember the request; the main loop does the rest."""
        self.requested = True

    def finish(self) -> None:
        """
        Ignore further signals; call it last, when the node is destroyed.

        `ros2 launch` sends SIGINT again to a process that is already ending.  Python has removed
        its handlers by then, and the node would be reported as killed although it ended cleanly.
        """
        for name in ('SIGINT', 'SIGTERM', 'SIGHUP'):
            number = getattr(signal, name, None)
            if number is not None:
                signal.signal(number, signal.SIG_IGN)


def init(args: list[str] | None = None) -> StopRequest:
    """Start rclpy without its signal handlers and return the stop flag."""
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    return StopRequest()


def declare(node: Node, name: str, default: Any, description: str) -> Any:
    """
    Declare one ROS parameter and return its value.

    An integer in the YAML file is accepted for a float.  The parameter is read only once, so it is
    read-only: `ros2 param set` fails with a message instead of having no effect.

    :param node: owner of the parameter.
    :param name: full name.
    :param default: value when the YAML file does not contain the parameter.
    :param description: text shown by `ros2 param describe`.
    :return: value from the YAML file, the command line or the default.
    """
    descriptor = ParameterDescriptor(description=description, read_only=True, dynamic_typing=True)
    return node.declare_parameter(name, default, descriptor).value


def unknown_parameters(node: Node) -> list[str]:
    """
    Return the names from YAML files and the command line that the node has not declared.

    ROS ignores a misspelled name without a message, and the node works with its default value.
    """
    given = getattr(node, '_parameter_overrides', {})  # rclpy has no public way to list them
    return sorted(name for name in given if not node.has_parameter(name))


def wait_for_delivery(publisher: Publisher, seconds: float = 0.3) -> None:
    """Wait until the subscribers have the last message, before the node is destroyed."""
    try:
        publisher.wait_for_all_acked(Duration(seconds=seconds))
    except Exception as error:
        # Not every middleware can wait.  The thruster watchdog of the simulator covers this case.
        print(f'cannot confirm the delivery of the last message: {error}')
