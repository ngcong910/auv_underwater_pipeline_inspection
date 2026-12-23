"""
Safety functions between the command sources and the thrusters.

Pure Python, no ROS.  Every function gets the current time as an argument, in seconds of a clock
that never jumps (`time.monotonic()`), so the logic can be tested without waiting.
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

MODE_IDLE = 'IDLE'
MODE_MANUAL = 'MANUAL'
MODE_AUTO = 'AUTO'
MODE_TEST = 'TEST'
MODES = (MODE_IDLE, MODE_MANUAL, MODE_AUTO, MODE_TEST)


def all_finite(values: Iterable[float]) -> bool:
    """Return True when no value is NaN or infinite."""
    return all(math.isfinite(value) for value in values)


def saturate(values: Sequence[float], limits: Sequence[float]) -> list[float]:
    """Limit every value to the range [-limit, +limit] of its own axis."""
    if len(values) != len(limits):
        raise ValueError(f'{len(values)} values but {len(limits)} limits')
    return [max(-limit, min(limit, value)) for value, limit in zip(values, limits)]


class SlewRateLimiter:
    """
    Limit how fast a command vector may change.

    All elements share one factor, so the output moves on a straight line from the old vector to
    the target.  Applied to the thruster forces this means that force and moment also move on a
    straight line, and that forces inside the thruster limits stay inside them.
    """

    def __init__(self, max_rate: float, size: int) -> None:
        """
        Start with a zero vector.

        :param max_rate: largest change of one element per second.
        :param size: number of elements.
        """
        if not (math.isfinite(max_rate) and max_rate > 0.0):
            raise ValueError('max_rate must be a positive number')
        self.max_rate = max_rate
        self._value = [0.0] * size

    @property
    def value(self) -> list[float]:
        """Return the last output."""
        return list(self._value)

    def reset(self) -> None:
        """Set the output to zero at once; every stop does this, stops are never slowed down."""
        self._value = [0.0] * len(self._value)

    def step(self, target: Sequence[float], dt: float) -> list[float]:
        """Move towards the target for dt seconds and return the new output."""
        if len(target) != len(self._value):
            raise ValueError(f'expected {len(self._value)} values, got {len(target)}')
        change = [float(new) - old for new, old in zip(target, self._value)]
        largest = max((abs(value) for value in change), default=0.0)
        allowed = self.max_rate * max(dt, 0.0)
        if largest <= allowed:
            self._value = [float(value) for value in target]
        else:
            factor = allowed / largest
            self._value = [old + factor * value for old, value in zip(self._value, change)]
        return self.value


class CommandWatchdog:
    """Tell whether a command or a sensor value arrived recently enough."""

    def __init__(self, timeout: float) -> None:
        """
        Start without any value, which counts as stale.

        :param timeout: largest accepted age [s].
        """
        if not timeout > 0.0:
            raise ValueError('timeout must be positive')
        self.timeout = timeout
        self._last: float | None = None

    def feed(self, now: float) -> None:
        """Note that a value arrived at the time now."""
        self._last = now

    def clear(self) -> None:
        """Forget the last value."""
        self._last = None

    def age(self, now: float) -> float:
        """Return the seconds since the last value, infinity when there was none."""
        return math.inf if self._last is None else max(0.0, now - self._last)

    def is_fresh(self, now: float) -> bool:
        """Return True when the last value is not older than the timeout."""
        return self.age(now) <= self.timeout


class FreshnessMonitor:
    """Watch the age of several named inputs, each with its own timeout."""

    def __init__(self, timeouts: Mapping[str, float]) -> None:
        """
        Create one watchdog per input.

        :param timeouts: input name -> largest accepted age [s].
        """
        self._watchdogs = {name: CommandWatchdog(value) for name, value in timeouts.items()}

    @property
    def names(self) -> tuple[str, ...]:
        """Return the names of the inputs."""
        return tuple(self._watchdogs)

    def feed(self, name: str, now: float) -> None:
        """Note that a value of this input arrived at the time now."""
        self._watchdogs[name].feed(now)

    def age(self, name: str, now: float) -> float:
        """Return the age of one input [s], infinity when it never arrived."""
        return self._watchdogs[name].age(now)

    def is_fresh(self, name: str, now: float) -> bool:
        """Return True when this input is not older than its timeout."""
        return self._watchdogs[name].is_fresh(now)

    def stale(self, now: float) -> list[str]:
        """Return the names of all inputs that are too old or never arrived."""
        return [name for name, dog in self._watchdogs.items() if not dog.is_fresh(now)]


class EmergencyStop:
    """
    Latched emergency stop.

    Once triggered it stays active until reset() is called.  A sender that takes its request back
    does not release it.
    """

    def __init__(self) -> None:
        """Start released."""
        self.active = False
        self.reason = ''

    def trigger(self, reason: str) -> bool:
        """Activate the stop; return True when it was not active before (first reason is kept)."""
        if self.active:
            return False
        self.active = True
        self.reason = reason
        return True

    def reset(self) -> bool:
        """Release the stop; return True when it was active."""
        was_active = self.active
        self.active = False
        self.reason = ''
        return was_active


class ModeSupervisor:
    """
    Decide which operating mode is really in force.

    - The sender must repeat the mode; when it is silent for longer than the timeout the mode
      falls back to IDLE.  A closed operator terminal therefore stops the vehicle.
    - An unknown mode counts as IDLE.
    - After the release of an emergency stop AUTO and TEST are refused until IDLE or MANUAL was
      received once: the release alone must never start an automatic motion.
    """

    def __init__(self, timeout: float) -> None:
        """
        Start in IDLE.

        :param timeout: largest accepted age of the last mode message [s], 0 = no limit.
        """
        self._watchdog = CommandWatchdog(math.inf if timeout == 0.0 else timeout)
        self._requested = MODE_IDLE
        self._known = True
        self._locked = False

    @property
    def requested(self) -> str:
        """Return the last requested mode, valid or not."""
        return self._requested

    def request(self, text: str, now: float) -> bool:
        """Take a mode message; return False when it is not one of MODES."""
        self._requested = text.strip().upper()
        self._known = self._requested in MODES
        self._watchdog.feed(now)
        if self._requested in (MODE_IDLE, MODE_MANUAL):
            self._locked = False
        return self._known

    def lock(self) -> None:
        """Refuse AUTO and TEST until the operator selects IDLE or MANUAL once."""
        self._locked = True

    def age(self, now: float) -> float:
        """Return the age of the last mode message [s], infinity when there was none."""
        return self._watchdog.age(now)

    def current(self, now: float) -> tuple[str, str]:
        """Return the mode in force and, when it is not the requested one, the reason."""
        if math.isinf(self._watchdog.age(now)):
            return MODE_IDLE, 'no operating mode received'
        if not self._watchdog.is_fresh(now):
            return MODE_IDLE, f'operating mode is older than {self._watchdog.timeout:g} s'
        if not self._known:
            return MODE_IDLE, f'unknown operating mode "{self._requested}"'
        if self._locked and self._requested in (MODE_AUTO, MODE_TEST):
            return MODE_IDLE, f'{self._requested} refused after an emergency stop: ' \
                              'select IDLE or MANUAL first'
        return self._requested, ''
