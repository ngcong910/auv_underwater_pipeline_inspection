"""
Check wiring, order and signs of the thrusters in the simulator.

pulse  every thruster forwards and backwards, sent directly to /auv/thrusters/setpoints;
       control_node must not be running.
axes   surge, sway, heave, roll, pitch and yaw in both directions through control_node (mode TEST),
       so allocation and safety are checked as well.

A constant downward force (--trim) balances the net buoyancy during the whole test, otherwise the
vehicle would rise to the surface.  All commands are open loop.  The motion is taken from the
ground truth of the simulator, therefore this is an evaluation tool and not part of the control.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Sequence

from ament_index_python.packages import get_package_share_directory
from auv_control.motion_analysis import (analyse, describe, expected_axes, Motion, table,
                                         wrong_axes, wrong_thrusters)
from auv_control.ros_utils import COMMAND, init, LATCHED, StopRequest, wait_for_delivery
from auv_control.safety import MODE_IDLE, MODE_TEST
from auv_control.thruster_allocation import AXES, ThrusterAllocation
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import WrenchStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.utilities import remove_ros_args
from std_msgs.msg import Float64MultiArray, String
from stonefish_ros2.msg import ThrusterState
import yaml

SETPOINT_TOPIC = '/auv/thrusters/setpoints'
WRENCH_TOPIC = '/auv/control/test_wrench'
MODE_TOPIC = '/auv/control/mode'
HEAVE = AXES.index('heave')

DISCOVERY_TIME = 10.0
"""Longest wait for the other nodes [s]; a busy computer needs several seconds to find them."""
SEND_PERIOD = 0.05
"""Time between two command messages [s]."""
DIVE_LEVEL = 0.4
"""Part of the largest downward force used to dive before the test."""

EXIT_OK, EXIT_WRONG, EXIT_REFUSED, EXIT_STOPPED = 0, 1, 2, 130


class Refused(Exception):
    """The test cannot be started or has to be ended early."""


class Interrupted(Exception):
    """The user pressed Ctrl+C or the program was asked to end."""


@dataclass(frozen=True)
class Case:
    """One pulse."""

    name: str
    command: tuple[float, ...]
    """Thruster commands T1..T8 in [-1, 1], with the trim."""
    wrench: tuple[float, ...]
    """Wanted force [N] and moment [N m], with the trim."""
    change: tuple[float, ...]
    """Force [N] and moment [N m] compared with the rest phase."""


@dataclass(frozen=True)
class Plan:
    """What to send during a test."""

    cases: Sequence[Case]
    dive: Case
    rest: Case
    send: Callable[[Case], None]
    stop: Callable[[], None]
    """Zero command, called at the end in any case."""


class PulseNode(Node):
    """Send commands and record the reaction of the vehicle."""

    def __init__(self, stop: StopRequest) -> None:
        """Connect the feedback topics; command publishers are created after the checks."""
        super().__init__('thruster_test')
        self._stop = stop
        self._runner = SingleThreadedExecutor()
        self._runner.add_node(self)
        self.motion: list[Motion] = []
        self.thrusters: list[tuple[float, Sequence[float]]] = []
        self.vehicle_status: dict[str, str] = {}
        self.create_subscription(Odometry, '/auv/ground_truth/odometry', self._on_odometry,
                                 qos_profile_sensor_data)
        self.create_subscription(ThrusterState, '/auv/thrusters/state', self._on_thrusters,
                                 qos_profile_sensor_data)
        self.create_subscription(DiagnosticArray, '/auv/safety/status', self._on_status, 10)

    def _on_odometry(self, message: Odometry) -> None:
        """Record one motion sample."""
        pose, twist = message.pose.pose, message.twist.twist
        position, rotation = pose.position, pose.orientation
        self.motion.append(Motion(
            time.monotonic(), (position.x, position.y, position.z),
            (rotation.x, rotation.y, rotation.z, rotation.w),
            (twist.linear.x, twist.linear.y, twist.linear.z),
            (twist.angular.x, twist.angular.y, twist.angular.z)))

    def _on_thrusters(self, message: ThrusterState) -> None:
        """Record the thrust of all thrusters."""
        self.thrusters.append((time.monotonic(), message.thrust))

    def _on_status(self, message: DiagnosticArray) -> None:
        """Keep the latest state of control_node."""
        for status in message.status:
            if status.name == 'control_node':
                self.vehicle_status = {item.key: item.value for item in status.values}

    @property
    def stopped(self) -> bool:
        """Return True while control_node reports an emergency stop."""
        return self.vehicle_status.get('estop_active') == 'true'

    def wait(self, seconds: float, send: Callable[[], None] | None = None) -> None:
        """
        Let time pass, handle messages and repeat a command.

        :param seconds: duration [s].
        :param send: called every SEND_PERIOD, None = send nothing.
        """
        end = time.monotonic() + seconds
        next_send = 0.0
        while (now := time.monotonic()) < end:
            if self._stop.requested or not rclpy.ok():
                raise Interrupted
            if send is not None and now >= next_send:
                next_send = now + SEND_PERIOD
                send()
            self._runner.spin_once(timeout_sec=min(0.01, max(0.0, end - now)))

    def wait_for(self, condition: Callable[[], bool], seconds: float, problem: str) -> None:
        """Wait until the condition holds; refuse the test after the given time [s]."""
        end = time.monotonic() + seconds
        while not condition():
            if time.monotonic() > end:
                raise Refused(problem)
            self.wait(0.1)

    def publishers_of(self, topic: str) -> list[str]:
        """Return the names of the nodes that publish on a topic, this one included."""
        return [info.node_name for info in self.get_publishers_info_by_topic(topic)]

    def rest(self, seconds: float, send: Callable[[], None]) -> None:
        """Wait until the vehicle is calm, at least `seconds` and at most three times as long."""
        self.wait(seconds, send)
        end = time.monotonic() + 2.0 * seconds
        while time.monotonic() < end and not self._calm():
            self.wait(0.2, send)

    def _calm(self) -> bool:
        """Tell whether the vehicle hardly moves and hardly turns."""
        if not self.motion:
            return False
        sample = self.motion[-1]
        return math.hypot(*sample.linear) < 0.03 and math.hypot(*sample.angular) < 0.015

    def record(self, seconds: float, send: Callable[[], None]) -> tuple[list[Motion], list[float]]:
        """
        Send a command and record the reaction.

        :param seconds: duration of the pulse [s].
        :param send: function that sends the command.
        :return: motion samples and the mean thrust T1..T8 [N] in the last third of the pulse.
        """
        self.motion, self.thrusters = self.motion[-1:], []
        begin = time.monotonic()
        self.wait(seconds, send)
        late = [thrust for stamp, thrust in self.thrusters if stamp > begin + seconds * 2 / 3]
        if len(self.motion) < 2 or not late:
            raise Refused('the simulator stopped to send odometry or thruster states')
        return self.motion, [float(sum(column)) / len(late) for column in zip(*late)]


def make_case(allocation: ThrusterAllocation, name: str, trim: Sequence[float],
              command: Sequence[float] | None = None,
              wrench: Sequence[float] | None = None) -> Case:
    """Create a case from thruster commands or from a wrench; the trim has to be included."""
    if wrench is not None:
        result = allocation.solve(wrench)
        command, total = allocation.force_to_setpoint(result.forces), result.wrench
    else:
        total = allocation.wrench_from_forces(allocation.setpoint_to_force(command))
    return Case(name, tuple(float(value) for value in command), tuple(total.tolist()),
                tuple((total - trim).tolist()))


def plan_pulses(node: PulseNode, allocation: ThrusterAllocation,
                options: argparse.Namespace) -> Plan:
    """Prepare the test of single thrusters; control_node must not be running."""
    names = options.thrusters or allocation.names
    unknown = [name for name in names if name not in allocation.names]
    if unknown:
        raise Refused(f'unknown thruster {", ".join(unknown)}; known: '
                      f'{", ".join(allocation.names)}')
    node.wait_for(lambda: node.count_subscribers(SETPOINT_TOPIC) > 0, DISCOVERY_TIME,
                  f'nobody listens on {SETPOINT_TOPIC}: is the simulator running?')
    if others := node.publishers_of(SETPOINT_TOPIC):
        raise Refused(f'{SETPOINT_TOPIC} is already used by {", ".join(others)}.  Stop '
                      'control_node first, or use the test "axes", which works through it.')
    trim = axis_wrench(HEAVE, options.trim)
    rest = make_case(allocation, 'rest', trim, wrench=trim)
    cases = []
    for name in names:
        for sign, mark in ((1.0, '+'), (-1.0, '-')):
            command = list(rest.command)
            command[allocation.names.index(name)] = sign * options.level
            cases.append(make_case(allocation, name + mark, trim, command=command))
    publisher = node.create_publisher(Float64MultiArray, SETPOINT_TOPIC, COMMAND)

    def send(case: Case) -> None:
        """Send thruster commands as long as nobody else does."""
        users = node.publishers_of(SETPOINT_TOPIC)
        if len(users) > 1:
            raise Refused(f'another node started to use {SETPOINT_TOPIC}: {", ".join(users)}')
        publisher.publish(Float64MultiArray(data=list(case.command)))

    def stop() -> None:
        """Send zeros."""
        publisher.publish(Float64MultiArray(data=[0.0] * len(allocation.names)))
        wait_for_delivery(publisher)

    dive = axis_wrench(HEAVE, DIVE_LEVEL * allocation.max_wrench(HEAVE))
    return Plan(cases, make_case(allocation, 'dive', trim, wrench=dive), rest, send, stop)


def plan_axes(node: PulseNode, allocation: ThrusterAllocation,
              options: argparse.Namespace) -> Plan:
    """Prepare the test of the six axes through control_node."""
    node.wait_for(lambda: node.count_subscribers(WRENCH_TOPIC) > 0, DISCOVERY_TIME,
                  f'nobody listens on {WRENCH_TOPIC}: start control_node first')
    if others := node.publishers_of(MODE_TOPIC):
        raise Refused(f'{", ".join(others)} controls the operating mode: close it first')
    node.wait_for(lambda: bool(node.vehicle_status), 5.0, 'no data on /auv/safety/status')
    if node.stopped:
        raise Refused('the emergency stop is active: call the service /auv/safety/reset first')
    trim = axis_wrench(HEAVE, options.trim)
    cases = []
    for name in options.axes or AXES:
        axis = AXES.index(name)
        for sign, mark in ((1.0, '+'), (-1.0, '-')):
            size = sign * options.level * allocation.max_wrench(axis, sign)
            wrench = [a + b for a, b in zip(trim, axis_wrench(axis, size))]
            cases.append(make_case(allocation, name + mark, trim, wrench=wrench))
    mode = node.create_publisher(String, MODE_TOPIC, LATCHED)
    publisher = node.create_publisher(WrenchStamped, WRENCH_TOPIC, COMMAND)

    def publish(text: str, wrench: Sequence[float]) -> None:
        """Send the operating mode and one wrench."""
        mode.publish(String(data=text))
        message = WrenchStamped()
        message.header.stamp = node.get_clock().now().to_msg()
        message.header.frame_id = 'auv/base_link'
        force, torque = message.wrench.force, message.wrench.torque
        force.x, force.y, force.z, torque.x, torque.y, torque.z = wrench
        publisher.publish(message)

    def send(case: Case) -> None:
        """Send a wrench as long as there is no emergency stop."""
        if node.stopped:
            raise Refused('emergency stop during the test')
        publish(MODE_TEST, case.wrench)

    def stop() -> None:
        """Leave the vehicle in IDLE."""
        publish(MODE_IDLE, [0.0] * 6)
        wait_for_delivery(publisher)
        wait_for_delivery(mode)

    # TEST is refused after the release of an emergency stop until IDLE was selected once.
    node.wait(0.5, lambda: publish(MODE_IDLE, [0.0] * 6))
    dive = axis_wrench(HEAVE, DIVE_LEVEL * allocation.max_wrench(HEAVE))
    return Plan(cases, make_case(allocation, 'dive', trim, wrench=dive),
                make_case(allocation, 'rest', trim, wrench=trim), send, stop)


def axis_wrench(axis: int, size: float) -> list[float]:
    """Return a wrench along one axis."""
    wrench = [0.0] * 6
    wrench[axis] = float(size)
    return wrench


def execute(node: PulseNode, allocation: ThrusterAllocation, plan: Plan,
            options: argparse.Namespace) -> list[dict[str, Any]]:
    """Run all pulses; the thrusters are at zero afterwards, whatever happens."""
    results = []
    try:
        node.wait(options.dive, lambda: plan.send(plan.dive))
        for case in plan.cases:
            node.rest(options.pause, lambda: plan.send(plan.rest))
            samples, thrust = node.record(options.duration, lambda: plan.send(case))
            results.append(judge(case, allocation, samples, thrust))
    finally:
        plan.stop()
    return results


def judge(case: Case, allocation: ThrusterAllocation, samples: Sequence[Motion],
          thrust: Sequence[float]) -> dict[str, Any]:
    """Compare one pulse with the expected direction and collect everything for the report."""
    response = analyse(samples)
    expected = expected_axes(case.change)
    axes = wrong_axes(response, expected)
    forces = allocation.setpoint_to_force(case.command)
    thrusters = [allocation.names[index] for index in wrong_thrusters(thrust, forces)]
    wrong = axes + thrusters
    print(f'{case.name:8s} {describe(response.effect, sorted(expected))}  ->  '
          + ('ok' if not wrong else 'WRONG: ' + ', '.join(wrong)), flush=True)
    return {
        'name': case.name,
        'command': _rounded(case.command),
        'expected_change': dict(zip(AXES, _rounded(case.change))),
        'expected_axes': {AXES[axis]: sign for axis, sign in expected.items()},
        'effect': dict(zip(AXES, _rounded(response.effect))),
        'displacement_m': _rounded(response.displacement),
        'window_s': round(response.window, 3),
        'depth_m': round(response.depth, 3),
        'expected_thrust_n': _rounded(forces.tolist()),
        'thrust_n': _rounded(thrust),
        'wrench_from_thrust': dict(zip(
            AXES, _rounded(allocation.wrench_from_forces(thrust).tolist()))),
        'wrong_axes': axes,
        'wrong_thrusters': thrusters,
        'passed': not wrong,
    }


def _rounded(values: Sequence[float]) -> list[float]:
    """Round numbers for the report."""
    return [round(float(value), 4) for value in values]


def report(results: Sequence[dict[str, Any]]) -> str:
    """Write the results as a text table."""
    rows = [['test', 'depth', 'expected', 'seen', 'other axes', 'result']]
    for result in results:
        wanted = [AXES.index(name) for name in result['expected_axes']]
        others = [axis for axis in range(len(AXES)) if axis not in wanted]
        effect = [result['effect'][name] for name in AXES]
        wrong = result['wrong_axes'] + result['wrong_thrusters']
        rows.append([
            result['name'], f'{result["depth_m"]:.1f} m',
            ' '.join(('+' if sign > 0 else '-') + name
                     for name, sign in result['expected_axes'].items()),
            describe(effect, wanted), describe(effect, others),
            'ok' if result['passed'] else 'WRONG ' + ' '.join(wrong)])
    return table(rows)


def parse(arguments: Sequence[str]) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(prog='thruster_test', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='test', required=True)
    pulse = commands.add_parser('pulse', help='one thruster at a time, without control_node')
    pulse.add_argument('--thrusters', nargs='+', metavar='NAME', help='default: T1 ... T8')
    axes = commands.add_parser('axes', help='six axes through control_node')
    axes.add_argument('--axes', nargs='+', choices=AXES, help='default: all')
    for command, level, meaning in (
            (pulse, 0.5, 'normalised command'),
            (axes, 0.4, 'part of the largest force or moment of the axis')):
        command.add_argument('--level', type=float, default=level,
                             help=f'{meaning}, 0..1 (default %(default)s)')
        command.add_argument('--duration', type=float, default=1.5,
                             help='length of a pulse [s] (default %(default)s)')
        command.add_argument('--pause', type=float, default=3.0,
                             help='shortest rest before a pulse [s] (default %(default)s)')
        command.add_argument('--dive', type=float, default=4.0,
                             help='push down for this time first [s] (default %(default)s)')
        command.add_argument('--trim', type=float, default=None,
                             help='constant downward force [N], default: net_buoyancy_n of '
                                  'thrusters.yaml')
        command.add_argument('--out', type=Path, default=None,
                             help='JSON report (default thruster_test_<test>.json)')
        command.add_argument('--thrusters-file', type=Path, default=None,
                             help='default: config/thrusters.yaml of this package')
    options = parser.parse_args(arguments)
    if not 0.0 < options.level <= 1.0:
        parser.error('--level must be in (0, 1]')
    if options.duration <= 0.0 or options.pause < 0.0 or options.dive < 0.0:
        parser.error('--duration must be positive, --pause and --dive must not be negative')
    return options


def main(args: list[str] | None = None) -> int:
    """Run one of the two tests and write the report."""
    options = parse(remove_ros_args(args=args if args is not None else sys.argv)[1:])
    stop = init(args)
    path = options.thrusters_file or (
        Path(get_package_share_directory('auv_control')) / 'config' / 'thrusters.yaml')
    data = yaml.safe_load(path.read_text(encoding='utf-8'))
    if options.trim is None:
        options.trim = float(data.get('net_buoyancy_n', 0.0))
    node = PulseNode(stop)
    try:
        allocation = ThrusterAllocation.from_description(data)
        node.wait(1.5)  # discovery of the other nodes
        node.wait_for(lambda: bool(node.motion and node.thrusters), 5.0,
                      'no data on /auv/ground_truth/odometry and /auv/thrusters/state: '
                      'is the simulator running?')
        plan = (plan_pulses if options.test == 'pulse' else plan_axes)(node, allocation, options)
        results = execute(node, allocation, plan, options)
    except Refused as error:
        print(f'thruster_test: {error}', file=sys.stderr)
        return EXIT_REFUSED
    except Interrupted:
        print('thruster_test: stopped, thrusters set to zero', file=sys.stderr)
        return EXIT_STOPPED
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    passed = all(result['passed'] for result in results)
    print('\n' + report(results) + '\n')
    out = options.out or Path(f'thruster_test_{options.test}.json')
    content = {
        'tool': 'auv_control thruster_test',
        'test': options.test,
        'finished_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'level': options.level,
        'duration_s': options.duration,
        'pause_s': options.pause,
        'trim_n': options.trim,
        'passed': passed,
        'results': results,
    }
    out.write_text(json.dumps(content, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(f'{sum(result["passed"] for result in results)} of {len(results)} correct, '
          f'report: {out.resolve()}')
    return EXIT_OK if passed else EXIT_WRONG


if __name__ == '__main__':
    sys.exit(main())
