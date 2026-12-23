"""
PID regulator for one axis: SKELETON, to be written by the student.

The interface is fixed so that the three controllers can use it; the calculation is missing.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PIDParameters:
    """
    Settings of one regulator; every field is a ROS parameter in config/controllers.yaml.

    [out] is the unit of the output (N or N m), [err] the unit of the error (m, m/s, rad, ...).
    The defaults switch everything off, they are not tuned values.
    """

    kp: float = 0.0
    """Proportional gain [out / err]."""
    ki: float = 0.0
    """Integral gain [out / (err s)]."""
    kd: float = 0.0
    """Derivative gain [out s / err]."""
    output_limit: float = 0.0
    """Largest size of the output [out]."""
    integral_limit: float = 0.0
    """Largest size of the integral part of the output [out]."""
    derivative_time_constant: float = 0.0
    """Time constant of the low-pass filter of the derivative part [s], 0 = no filter."""


class PID:
    """
    PID regulator for one axis.

    TODO(student): write `reset` and `update`.  A correct implementation must handle

    - saturation: the output never leaves [-output_limit, +output_limit],
    - integrator wind-up while the output is saturated,
    - measurement noise and setpoint steps in the derivative part,
    - a time step that is not constant, also dt = 0,
    - NaN or infinite input: it must not stay in the memory of the regulator,
    - starting without a jump of the output.
    """

    def __init__(self, parameters: PIDParameters) -> None:
        """
        Keep the settings.

        :param parameters: gains and limits.
        """
        self.parameters = parameters

    def reset(self) -> None:
        """Forget the past; called before the first use and after every pause."""
        raise NotImplementedError('TODO(student): PID.reset')

    def update(self, error: float, dt: float, error_rate: float | None = None) -> float:
        """
        Compute one output value.

        :param error: setpoint minus measurement [err]; angles are already wrapped to (-pi, pi].
        :param dt: time since the previous call [s], nominally 0.02 s in control_node.
        :param error_rate: measured rate of the error [err/s] when a sensor provides it (for
            example the gyroscope), None when it is not measured.
        :return: output [out] inside [-output_limit, +output_limit].
        """
        raise NotImplementedError('TODO(student): PID.update')
