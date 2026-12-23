"""
Support code of the nodes: parameters, guarded student modules and status entries.

This file is the same in auv_navigation and auv_perception, so that the two packages do not
depend on each other; a unit test keeps the copies equal.  ROS is imported only inside the
functions that need it, everything else can be tested without ROS.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from enum import IntEnum
import math
import time
import traceback
from typing import Any, Callable, Iterable

ERROR_REPORT_PERIOD = 10.0
"""Shortest time between two error reports of the same module [s]."""
STUDENT_MARK = 'TODO(student)'
"""Start of the text in every NotImplementedError of a skeleton."""


# ------------------------------------------------------------------------------------ parameters
def coerce_value(name: str, value: Any, default: Any) -> Any:
    """
    Convert a parameter value to the type of its default value.

    An integer is accepted where a floating point number is expected (`20` for `20.0`).  Every
    other difference is an error, because it usually is a typing mistake in the YAML file.

    :param name: parameter name, used in the error text.
    :param value: value from ROS or from a YAML file.
    :param default: value that defines the type; a tuple also defines the number of elements.
    :return: the value as bool, int, float, str or tuple.
    """
    if isinstance(default, tuple):
        if isinstance(value, (str, bytes)) or not hasattr(value, '__iter__'):
            raise ValueError(f'parameter {name}: expected a list, got {value!r}')
        items = list(value)
        if len(items) != len(default):
            raise ValueError(
                f'parameter {name}: expected {len(default)} values, got {len(items)}')
        return tuple(coerce_value(f'{name}[{index}]', item, reference)
                     for index, (item, reference) in enumerate(zip(items, default)))
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        raise ValueError(f'parameter {name}: expected true or false, got {value!r}')
    if isinstance(default, float):
        if is_number and math.isfinite(value):
            return float(value)
        raise ValueError(f'parameter {name}: expected a finite number, got {value!r}')
    if isinstance(default, int):
        if is_number and math.isfinite(value) and float(value).is_integer():
            return int(value)
        raise ValueError(f'parameter {name}: expected a whole number, got {value!r}')
    if isinstance(default, str):
        if isinstance(value, str):
            return value
        raise ValueError(f'parameter {name}: expected text in quotes, got {value!r}')
    raise TypeError(f'parameter {name}: type {type(default).__name__} is not supported')


def load_parameters(node: Any, group: str, cls: type) -> Any:
    """
    Declare one ROS parameter for every field of a dataclass and return the filled dataclass.

    The parameters are read once at start-up.  They are declared read-only, so that
    `ros2 param set` fails with a message instead of being ignored: edit the YAML file and start
    the node again.

    :param node: rclpy node.
    :param group: name in front of the field name, for example `sensors` gives `sensors.gravity`;
        empty for parameters without a group.
    :param cls: dataclass in which every field has a default value.
    :return: instance of cls; its own checks (`__post_init__`) have passed.
    """
    from rcl_interfaces.msg import ParameterDescriptor

    values = {}
    for item in dataclasses.fields(cls):
        name = f'{group}.{item.name}' if group else item.name
        default = list(item.default) if isinstance(item.default, tuple) else item.default
        parameter = node.declare_parameter(
            name, default, ParameterDescriptor(read_only=True, dynamic_typing=True))
        values[item.name] = coerce_value(name, parameter.value, item.default)
    return cls(**values)


def require(condition: bool, text: str) -> None:
    """Raise a ValueError with this text when a condition on a parameter is not met."""
    if not condition:
        raise ValueError(text)


# ---------------------------------------------------------------------------------------- status
class Level(IntEnum):
    """Severity of a status entry, same numbers as diagnostic_msgs/DiagnosticStatus."""

    OK = 0
    WARN = 1
    ERROR = 2
    STALE = 3


@dataclass(frozen=True)
class StatusEntry:
    """One line of a diagnostic_msgs/DiagnosticArray."""

    name: str
    """What the line is about, for example `navigation/input/imu`."""
    level: Level
    """Severity."""
    message: str
    """Short text for a human reader."""
    values: dict[str, Any] = field(default_factory=dict)
    """Further details; converted to text when the message is built."""


def to_diagnostic_array(entries: Iterable[StatusEntry], stamp: Any) -> Any:
    """
    Build a diagnostic_msgs/DiagnosticArray.

    :param entries: lines of the message.
    :param stamp: builtin_interfaces/Time of the message.
    """
    from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue

    message = DiagnosticArray()
    message.header.stamp = stamp
    for entry in entries:
        status = DiagnosticStatus()
        status.level = bytes([entry.level])
        status.name = entry.name
        status.message = entry.message
        status.hardware_id = 'auv'
        status.values = [KeyValue(key=key, value=str(value))
                         for key, value in entry.values.items()]
        message.status.append(status)
    return message


def stamp_to_seconds(stamp: Any) -> float:
    """Convert builtin_interfaces/Time to seconds (resolution better than 1 microsecond)."""
    return float(stamp.sec) + 1e-9 * float(stamp.nanosec)


# ------------------------------------------------------------------------------- student modules
def has_open_task(function: Callable[..., Any]) -> bool:
    """Return True when the code of a function still contains the text TODO(student)."""
    code = getattr(function, '__code__', None)
    constants = getattr(code, 'co_consts', ())
    return any(isinstance(value, str) and value.startswith(STUDENT_MARK) for value in constants)


@dataclass
class _ModuleRecord:
    """What is known about one module."""

    enabled: bool = True
    open_tasks: tuple[str, ...] = ()
    calls: int = 0
    announced: bool = False
    missing: dict[str, str] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    working: set[str] = field(default_factory=set)
    last_report: float = -math.inf
    longest_ms: float = 0.0


class ModuleGuard:
    """
    Call student modules so that a missing or broken one never stops the node.

    - `NotImplementedError` means "module not available": it is written to the log once per module
      and shown in the status topic.
    - Any other exception is a bug in the module: it is written to the log with its traceback (at
      most once per ERROR_REPORT_PERIOD and module) and shown as an error in the status topic.
    - A result of the wrong type, or one whose method `check` raises an exception, is a bug too.
    """

    def __init__(self, log_warning: Callable[[str], Any], log_error: Callable[[str], Any],
                 clock: Callable[[], float] = time.monotonic) -> None:
        """
        Start without any module.

        :param log_warning: writes one line with the severity WARN.
        :param log_error: writes one line with the severity ERROR.
        :param clock: time in seconds that never jumps, only replaced in tests.
        """
        self._log_warning = log_warning
        self._log_error = log_error
        self._clock = clock
        self._records: dict[str, _ModuleRecord] = {}

    def register(self, name: str, enabled: bool, *functions: Callable[..., Any]) -> None:
        """
        Add a module.

        :param name: name in the log and in the status topic.
        :param enabled: False = the module is never called (switched off in the YAML file).
        :param functions: functions of the module; those that still contain TODO(student) are
            shown in the status topic before they are called for the first time.
        """
        self._records[name] = _ModuleRecord(enabled, tuple(
            function.__name__ for function in functions if has_open_task(function)))

    def unfinished(self) -> list[str]:
        """Return the names of the modules that still contain TODO(student)."""
        return [name for name, record in self._records.items() if record.open_tasks]

    def run(self, name: str, function: Callable[..., Any], *args: Any) -> bool:
        """
        Call a function that returns nothing.

        :return: True when the function was called and finished without an exception.
        """
        return self._invoke(name, function, args, None, None)[0]

    def call(self, name: str, function: Callable[..., Any], *args: Any,
             expect: type | None = None, check: Callable[[Any], Any] | None = None) -> Any:
        """
        Call a function and return its result.

        :param expect: type of a usable result.  When it has a method `check`, that is called too.
        :param check: further test of the result; it raises an exception when something is wrong.
        :return: the result; None when the module has no result, is switched off, is not
            implemented or failed.  None is therefore always "no result".
        """
        return self._invoke(name, function, args, expect, check)[1]

    def _invoke(self, name: str, function: Callable[..., Any], args: tuple[Any, ...],
                expect: type | None, check: Callable[[Any], Any] | None) -> tuple[bool, Any]:
        """Call function(*args); return whether it succeeded, and the result."""
        record = self._records[name]
        if not record.enabled:
            return False, None
        step = getattr(function, '__name__', 'call')
        record.calls += 1
        start = self._clock()
        try:
            result = function(*args)
            if expect is not None and result is not None:
                if not isinstance(result, expect):
                    raise TypeError(f'{step} returned {type(result).__name__}, '
                                    f'expected {expect.__name__}')
                if hasattr(result, 'check'):
                    result.check()
            if check is not None and result is not None:
                check(result)
        except NotImplementedError as error:
            record.missing[step] = str(error) or f'{step} raises NotImplementedError'
            record.errors.pop(step, None)
            record.working.discard(step)
            if not record.announced:
                record.announced = True
                self._log_warning(f'module "{name}" is not available: {record.missing[step]}. '
                                  'The node keeps running without it.')
            return False, None
        except Exception as error:
            record.errors[step] = f'{type(error).__name__}: {error}'
            record.missing.pop(step, None)
            record.working.discard(step)
            now = self._clock()
            if now - record.last_report >= ERROR_REPORT_PERIOD:
                record.last_report = now
                self._log_error(f'module "{name}" failed in {step}, its result is ignored:\n'
                                f'{traceback.format_exc()}')
            return False, None
        record.longest_ms = max(record.longest_ms, 1000.0 * (self._clock() - start))
        record.missing.pop(step, None)
        record.errors.pop(step, None)
        record.working.add(step)
        return True, result

    def is_available(self, name: str) -> bool:
        """Return False when the module is switched off or known to be not implemented."""
        record = self._records[name]
        return record.enabled and not (record.missing and not record.working)

    def entries(self, prefix: str) -> list[StatusEntry]:
        """
        Describe every module for the status topic.

        :param prefix: text in front of the module names, for example `navigation/module/`.
        """
        result = []
        for name, record in self._records.items():
            values: dict[str, Any] = {'calls': record.calls}
            if not record.enabled:
                level, text = Level.OK, 'switched off by parameter'
            elif record.errors:
                level, text = Level.ERROR, '; '.join(
                    f'{step}: {error}' for step, error in record.errors.items())
            elif record.missing:
                level = Level.WARN
                text = 'only partly implemented' if record.working else 'not implemented'
                values['missing'] = ', '.join(sorted(record.missing))
            elif record.calls == 0 and record.open_tasks:
                level, text = Level.WARN, 'not implemented (not used yet)'
                values['missing'] = ', '.join(record.open_tasks)
            elif record.calls == 0:
                level, text = Level.OK, 'not used yet'
            else:
                level, text = Level.OK, 'running'
            if record.working:
                values['longest_call_ms'] = f'{record.longest_ms:.1f}'
            result.append(StatusEntry(prefix + name, level, text, values))
        return result
