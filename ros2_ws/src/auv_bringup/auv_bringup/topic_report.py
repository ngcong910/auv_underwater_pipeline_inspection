"""Judge the measured topic rates, used by topic_check.py (plain Python, no ROS)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

SETPOINT_TOPIC = '/auv/thrusters/setpoints'
LOWEST_SHARE = 0.8
"""A topic is too slow below this part of its nominal rate."""


@dataclass(frozen=True)
class Verdict:
    """Result for one line of the table."""

    name: str
    text: str
    ok: bool


def judge(name: str, wanted: Mapping[str, Any], publishers: int, rate: float) -> Verdict:
    """
    Compare one topic with the expectation.

    :param name: topic.
    :param wanted: entry of sensors.yaml: rate_hz and required.
    :param publishers: number of publishers found.
    :param rate: measured rate [Hz].
    """
    nominal = float(wanted['rate_hz'])
    if publishers == 0:
        required = bool(wanted['required'])
        return Verdict(name, 'MISSING' if required else 'not in this sensor profile', not required)
    if rate <= 0.0:
        return Verdict(name, 'SILENT: published, but no message arrived', False)
    text = f'{rate:.1f} Hz of {nominal:g} Hz'
    if rate < LOWEST_SHARE * nominal:
        return Verdict(name, 'SLOW: ' + text, False)
    return Verdict(name, 'ok, ' + text, True)


def judge_commands(subscribers: int, publishers: int) -> Verdict:
    """Check who listens and who talks on the only command input of the simulator."""
    if subscribers == 0:
        return Verdict(SETPOINT_TOPIC, 'MISSING: the simulator does not listen', False)
    if publishers > 1:
        return Verdict(SETPOINT_TOPIC, f'CONFLICT: {publishers} nodes send commands', False)
    text = 'one node sends commands' if publishers else 'no control node, the vehicle drifts'
    return Verdict(SETPOINT_TOPIC, f'ok, {text}', True)


def report(verdicts: Sequence[Verdict]) -> str:
    """Write the result as a table."""
    width = max(len(verdict.name) for verdict in verdicts)
    lines = [f'{verdict.name:{width}}  {verdict.text}' for verdict in verdicts]
    wrong = sum(not verdict.ok for verdict in verdicts)
    lines.append(f'{wrong} problem(s)' if wrong else 'simulator and ROS 2 are connected')
    return '\n'.join(lines)
