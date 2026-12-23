"""
Attitude controller (roll, pitch, heading): SKELETON, to be written by the student.

control_node calls it at 50 Hz in the modes MANUAL and AUTO when `attitude_controller.enabled` is
true in config/controllers.yaml.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from auv_control.pid import PIDParameters
from auv_control.vehicle_state import MotionCommand, VehicleState


@dataclass(frozen=True)
class AttitudeParameters:
    """
    Settings, ROS parameters `attitude_controller.*`.

    Fields may be added or changed: control_node declares one ROS parameter for every field.
    """

    roll: PIDParameters = field(default_factory=PIDParameters)
    """Regulator of the roll angle, output Mx [N m], error [rad]."""
    pitch: PIDParameters = field(default_factory=PIDParameters)
    """Regulator of the pitch angle, output My [N m], error [rad]."""
    yaw: PIDParameters = field(default_factory=PIDParameters)
    """Regulator of the heading, output Mz [N m], error [rad]."""


class AttitudeController:
    """
    Compute the moments that keep roll and pitch level and hold or turn the heading.

    TODO(student): write `reset` and `update`.  A correct implementation must handle

    - angles that wrap at +-180 deg,
    - `state.attitude_valid == False` (IMU silent): the angles are NaN then,
    - what the heading setpoint is while the pilot turns (command.r not zero) and after that,
    - the limited moment of the thrusters (pitch is by far the weakest axis of this vehicle),
    - the passive righting moment of the hull, which already acts on roll and pitch,
    - gyroscope noise and the slow yaw drift of the IMU.
    """

    def __init__(self, parameters: AttitudeParameters) -> None:
        """
        Keep the settings.

        :param parameters: gains and limits of the three axes.
        """
        self.parameters = parameters

    def reset(self, state: VehicleState) -> None:
        """
        Prepare to take over control.

        Called before the first `update` and after every pause: stop, stale command, change of the
        operating mode.

        :param state: feedback at this moment.
        """
        raise NotImplementedError('TODO(student): AttitudeController.reset')

    def update(self, command: MotionCommand, state: VehicleState, dt: float) -> Sequence[float]:
        """
        Compute one control step.

        :param command: wanted motion of the pilot or of the guidance; p, q, r [rad/s] are used
            here, all other fields may be ignored.
        :param state: feedback: roll, pitch, yaw [rad] and p, q, r [rad/s].
        :param dt: time since the previous call [s], nominally 0.02 s, always > 0.
        :return: six numbers [Fx, Fy, Fz, Mx, My, Mz], N and N m, body FRD, about the centre of
            gravity.  They are added to the open-loop part, so an axis that is not controlled
            here must be 0.
        """
        raise NotImplementedError('TODO(student): AttitudeController.update')
