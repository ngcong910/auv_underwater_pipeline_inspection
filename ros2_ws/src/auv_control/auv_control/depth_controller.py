"""
Depth (or altitude) controller: SKELETON, to be written by the student.

control_node calls it at 50 Hz in the modes MANUAL and AUTO when `depth_controller.enabled` is true
in config/controllers.yaml.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from auv_control.pid import PIDParameters
from auv_control.vehicle_state import MotionCommand, VehicleState


@dataclass(frozen=True)
class DepthParameters:
    """
    Settings, ROS parameters `depth_controller.*`.

    Fields may be added or changed: control_node declares one ROS parameter for every field.
    """

    depth: PIDParameters = field(default_factory=PIDParameters)
    """Regulator of the depth, output Fz [N], error [m]."""


class DepthController:
    """
    Compute the vertical force that holds or changes the depth.

    TODO(student): write `reset` and `update`.  A correct implementation must handle

    - signs: depth and Fz are positive down,
    - `state.depth_valid == False` (pressure sensor silent): the depth is NaN then,
    - what the depth setpoint is while the pilot moves up or down (command.w not zero) and after,
    - the constant net buoyancy of the vehicle (it floats up with the thrusters off),
    - Fz acts along the body z axis, which is not vertical when the vehicle rolls or pitches,
    - the pressure sensor is not at the centre of the hull, so pitching changes the reading,
    - the limited force of the thrusters, which is smaller upwards than downwards,
    - if you add altitude control (state.altitude, state.altitude_valid): only one of depth and
      altitude may be in force at a time.
    """

    def __init__(self, parameters: DepthParameters) -> None:
        """
        Keep the settings.

        :param parameters: gains and limits.
        """
        self.parameters = parameters

    def reset(self, state: VehicleState) -> None:
        """
        Prepare to take over control.

        Called before the first `update` and after every pause: stop, stale command, change of the
        operating mode.

        :param state: feedback at this moment.
        """
        raise NotImplementedError('TODO(student): DepthController.reset')

    def update(self, command: MotionCommand, state: VehicleState, dt: float) -> Sequence[float]:
        """
        Compute one control step.

        :param command: wanted motion of the pilot or of the guidance; w [m/s, positive down] is
            used here, all other fields may be ignored.
        :param state: feedback: depth [m, positive down], altitude [m], attitude [rad].
        :param dt: time since the previous call [s], nominally 0.02 s, always > 0.
        :return: six numbers [Fx, Fy, Fz, Mx, My, Mz], N and N m, body FRD, about the centre of
            gravity.  They are added to the open-loop part, so an axis that is not controlled
            here must be 0.
        """
        raise NotImplementedError('TODO(student): DepthController.update')
