"""
Check parameter values, and translate the dataclasses of the controllers to ROS names and back.

A dataclass field `roll` of type PIDParameters with a field `kp` becomes the ROS parameter
`attitude_controller.roll.kp`.  A field added to a dataclass is available in the YAML file at once.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass, replace
import math
from typing import Any, Mapping


def number(name: str, value: Any, lowest: float = -math.inf, highest: float = math.inf) -> float:
    """
    Check a parameter that is one number; NaN and infinity are refused.

    A limit also protects the watchdogs: a timeout of `inf` would switch one off unnoticed.

    :param name: ROS parameter name, used in the error message.
    :param value: value read from ROS, an integer is accepted.
    :param lowest: smallest accepted value.
    :param highest: largest accepted value.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'parameter {name}: expected a number, got {value!r}')
    if not (math.isfinite(value) and lowest <= value <= highest):
        raise ValueError(f'parameter {name} must be between {lowest:g} and {highest:g}, '
                         f'got {value:g}')
    return float(value)


def numbers(name: str, value: Any, count: int | None = None) -> list[float]:
    """
    Check a parameter that is a list of numbers.

    :param name: ROS parameter name, used in the error message.
    :param value: value read from ROS.
    :param count: wanted number of elements, None = any number.
    """
    if isinstance(value, (str, bytes)) or not hasattr(value, '__iter__'):
        raise ValueError(f'parameter {name}: expected a list of numbers, got {value!r}')
    result = [number(f'{name}[{index}]', element) for index, element in enumerate(value)]
    if count is not None and len(result) != count:
        raise ValueError(f'parameter {name}: expected {count} numbers, got {len(result)}')
    return result


def flatten(parameters: Any, prefix: str) -> dict[str, Any]:
    """
    List all values of a (nested) dataclass under their ROS parameter names.

    :param parameters: dataclass object with the default values: float, int, bool, str, tuples of
        numbers or further dataclasses.
    :param prefix: name in front of the first dot.
    :return: ROS parameter name -> value.
    """
    values: dict[str, Any] = {}
    for item in fields(parameters):
        name = f'{prefix}.{item.name}'
        value = getattr(parameters, item.name)
        if is_dataclass(value):
            values.update(flatten(value, name))
        else:
            values[name] = list(value) if isinstance(value, tuple) else value
    return values


def rebuild(parameters: Any, prefix: str, values: Mapping[str, Any]) -> Any:
    """
    Return a copy of the dataclass object filled with the values read from ROS.

    :param parameters: dataclass object with the default values, it also defines the types.
    :param prefix: name in front of the first dot.
    :param values: ROS parameter name -> value.
    :return: new object of the same class.
    """
    changes: dict[str, Any] = {}
    for item in fields(parameters):
        name = f'{prefix}.{item.name}'
        default = getattr(parameters, item.name)
        if is_dataclass(default):
            changes[item.name] = rebuild(default, name, values)
        else:
            changes[item.name] = convert(name, values[name], default)
    return replace(parameters, **changes)


def convert(name: str, value: Any, default: Any) -> Any:
    """
    Convert a parameter value to the type of its default value.

    YAML gives an integer for `kp: 2`; it is accepted where a float is expected.  Infinity is
    allowed, it may stand for "no limit"; NaN never is.

    :param name: ROS parameter name, used in the error message.
    :param value: value read from ROS.
    :param default: value that defines the type.
    :return: converted value.
    :raises ValueError: when the value does not fit.
    """
    if isinstance(default, tuple):
        return tuple(numbers(name, value))
    if isinstance(default, float) and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if type(value) is not type(default) or (isinstance(value, float) and math.isnan(value)):
        raise ValueError(f'parameter {name} must be of type {type(default).__name__}, '
                         f'got {value!r}')
    return value
