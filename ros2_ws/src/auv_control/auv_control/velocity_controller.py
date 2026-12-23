"""
Velocity controller (surge, sway, heave): SKELETON, to be written by the student.

control_node calls it at 50 Hz in the modes MANUAL and AUTO when `velocity_controller.enabled` is
true in config/controllers.yaml.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from auv_control.pid import PIDParameters
from auv_control.vehicle_state import MotionCommand, VehicleState


@dataclass(frozen=True)
class VelocityParameters:
    """
    Settings, ROS parameters `velocity_controller.*`.

    Fields may be added or changed: control_node declares one ROS parameter for every field.
    """

    surge: PIDParameters = field(default_factory=PIDParameters)
    """Regulator of the forward velocity, output Fx [N], error [m/s]."""
    sway: PIDParameters = field(default_factory=PIDParameters)
    """Regulator of the sideways velocity, output Fy [N], error [m/s]."""
    heave: PIDParameters = field(default_factory=PIDParameters)
    """Regulator of the vertical velocity, output Fz [N], error [m/s]."""


class VelocityController:
    """
    Compute the forces that make the vehicle move with the wanted velocity.

    TODO(student): write `reset` and `update`.  A correct implementation must handle

    - `state.velocity_valid == False` (DVL silent or without bottom lock): u, v, w are NaN then,
    - the low rate of the DVL (10 Hz) compared with the control rate (50 Hz),
    - the difference between velocity over ground (DVL) and through the water (drag, current),
    - drag that does not grow linearly with the velocity,
    - the open-loop part that control_node adds to the same axes (see open_loop_gain),
    - the DVL is not at the centre of the hull, so turning adds to its reading,
    - who controls heave when the depth controller is enabled as well.
    """

    def __init__(self, parameters: VelocityParameters) -> None:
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
        raise NotImplementedError('TODO(student): VelocityController.reset')

    def update(self, command: MotionCommand, state: VehicleState, dt: float) -> Sequence[float]:
        """
        Compute one control step.

        :param command: wanted motion of the pilot or of the guidance; u, v, w [m/s] in the body
            frame are used here, all other fields may be ignored.
        :param state: feedback: u, v, w [m/s] over ground in the body frame.
        :param dt: time since the previous call [s], nominally 0.02 s, always > 0.
        :return: six numbers [Fx, Fy, Fz, Mx, My, Mz], N and N m, body FRD, about the centre of
            gravity.  They are added to the open-loop part, so an axis that is not controlled
            here must be 0.
        """
        raise NotImplementedError('TODO(student): VelocityController.update')
