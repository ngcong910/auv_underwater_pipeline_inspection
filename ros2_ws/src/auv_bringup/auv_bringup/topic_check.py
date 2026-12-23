"""
Check the connection between the simulator and ROS 2 by measuring the rate of every topic.

ros2 run auv_bringup topic_check --seconds 5

The list of topics is in config/sensors.yaml.  Nothing is published, so the check can run at any
time.  Exit code 0 = everything needed is there, 1 = something is missing or too slow.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any, Mapping

from ament_index_python.packages import get_package_share_directory
from auv_bringup.topic_report import judge, judge_commands, report, SETPOINT_TOPIC, Verdict
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.utilities import remove_ros_args
from rosidl_runtime_py.utilities import get_message
import yaml


class TopicCheck(Node):
    """Count the messages of the topics in sensors.yaml."""

    def __init__(self, topics: Mapping[str, Mapping[str, Any]]) -> None:
        """
        Subscribe to all topics.

        :param topics: topic -> entry of sensors.yaml.
        """
        super().__init__('topic_check')
        self._topics = topics
        self._count = dict.fromkeys(topics, 0)
        quality = QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT)
        for name, entry in topics.items():
            self.create_subscription(
                get_message(entry['type']), name, self._counter(name), quality, raw=True)

    def _counter(self, name: str) -> Any:
        """Return a callback that counts the messages of one topic."""
        def count(message: bytes) -> None:
            """Count one message without decoding it."""
            self._count[name] += 1
        return count

    def measure(self, seconds: float) -> list[Verdict]:
        """Wait until the topics are connected, count for the given time and judge."""
        executor = SingleThreadedExecutor()
        executor.add_node(self)
        self._spin(executor, 2.0)
        self._count = dict.fromkeys(self._topics, 0)
        begin = time.monotonic()
        self._spin(executor, seconds)
        passed = time.monotonic() - begin
        verdicts = [judge(name, entry, self.count_publishers(name), self._count[name] / passed)
                    for name, entry in self._topics.items()]
        return [*verdicts, judge_commands(self.count_subscribers(SETPOINT_TOPIC),
                                          self.count_publishers(SETPOINT_TOPIC))]

    @staticmethod
    def _spin(executor: SingleThreadedExecutor, seconds: float) -> None:
        """Handle messages for some time."""
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0.0:
            executor.spin_once(timeout_sec=left)


def main(args: list[str] | None = None) -> int:
    """Run the check once."""
    parser = argparse.ArgumentParser(prog='topic_check', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seconds', type=float, default=5.0,
                        help='measuring time [s] (default %(default)s)')
    parser.add_argument('--config', type=Path, default=None,
                        help='default: config/sensors.yaml of this package')
    options = parser.parse_args(remove_ros_args(args=args if args is not None else sys.argv)[1:])
    path = options.config or (
        Path(get_package_share_directory('auv_bringup')) / 'config' / 'sensors.yaml')
    topics = yaml.safe_load(path.read_text(encoding='utf-8'))['topics']
    rclpy.init(args=args)
    node = TopicCheck(topics)
    try:
        verdicts = node.measure(max(0.5, options.seconds))
    except (KeyboardInterrupt, ExternalShutdownException):
        return 130
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    print(report(verdicts))
    return 0 if all(verdict.ok for verdict in verdicts) else 1


if __name__ == '__main__':
    sys.exit(main())
