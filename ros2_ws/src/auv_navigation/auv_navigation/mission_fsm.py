"""
Mission states, allowed transitions and the transition checker; the decisions are a SKELETON.

Finished: the list of states, the table TRANSITIONS and MissionStateMachine, which refuses every
change that is not in the table.  To be written by the student: MissionLogic, which decides when
to change the state and which guidance module runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping

from auv_navigation.interfaces import (
    check_command, GuidanceCommand, GuidanceModule, GuidanceResult, StateEstimate)
from auv_navigation.sensor_processing import SensorSnapshot

MODE_IDLE = 'IDLE'
MODE_MANUAL = 'MANUAL'
MODE_AUTO = 'AUTO'
MODE_TEST = 'TEST'
MODES = (MODE_IDLE, MODE_MANUAL, MODE_AUTO, MODE_TEST)
"""Operating modes on /auv/control/mode."""


class MissionState(Enum):
    """States of the mission; the value is the text on /auv/navigation/mission_state."""

    DEPLOYMENT = 'DEPLOYMENT'
    INITIALIZATION = 'INITIALIZATION'
    STABILIZATION = 'STABILIZATION'
    DIVING = 'DIVING'
    PIPELINE_SEARCH = 'PIPELINE_SEARCH'
    PIPELINE_ACQUIRE = 'PIPELINE_ACQUIRE'
    PIPELINE_FOLLOW = 'PIPELINE_FOLLOW'
    INSPECTION = 'INSPECTION'
    MISSION_COMPLETE = 'MISSION_COMPLETE'
    PIPELINE_LOST = 'PIPELINE_LOST'
    REACQUIRE_PIPELINE = 'REACQUIRE_PIPELINE'
    SAFE_HOLD = 'SAFE_HOLD'
    ABORT_MISSION = 'ABORT_MISSION'


_S = MissionState

DESCRIPTIONS: Mapping[MissionState, str] = {
    _S.DEPLOYMENT: 'The vehicle is put into the water; nothing has been checked yet.',
    _S.INITIALIZATION: 'Sensors and communication are checked, the thrusters are idle.',
    _S.STABILIZATION: 'Tilt and motion left over from the release are brought to rest.',
    _S.DIVING: 'The vehicle goes down to its working height above the bottom.',
    _S.PIPELINE_SEARCH: 'The pipeline has not been seen yet and is being looked for.',
    _S.PIPELINE_ACQUIRE: 'The pipeline is in view; the vehicle moves above it and lines up.',
    _S.PIPELINE_FOLLOW: 'The vehicle moves along the pipeline.',
    _S.INSPECTION: 'The vehicle looks at one place of the pipeline more closely.',
    _S.MISSION_COMPLETE: 'The planned section has been inspected.  End state.',
    _S.PIPELINE_LOST: 'The pipeline has just gone out of view.',
    _S.REACQUIRE_PIPELINE: 'The pipeline is looked for near the place where it was lost.',
    _S.SAFE_HOLD: 'Something is wrong; the vehicle waits at its place in a safe way.',
    _S.ABORT_MISSION: 'The mission is given up.  End state.',
}
"""Meaning of every state."""

MAIN_SEQUENCE = (
    _S.DEPLOYMENT, _S.INITIALIZATION, _S.STABILIZATION, _S.DIVING, _S.PIPELINE_SEARCH,
    _S.PIPELINE_ACQUIRE, _S.PIPELINE_FOLLOW, _S.INSPECTION, _S.MISSION_COMPLETE)
"""Course of a mission without any trouble, as laid down in the project specification."""
RECOVERY_STATES = (_S.PIPELINE_LOST, _S.REACQUIRE_PIPELINE, _S.SAFE_HOLD, _S.ABORT_MISSION)
"""Additional states of the project specification for everything that goes wrong."""

TRANSITIONS: Mapping[MissionState, frozenset[MissionState]] = {
    _S.DEPLOYMENT: frozenset({_S.INITIALIZATION, _S.ABORT_MISSION}),
    _S.INITIALIZATION: frozenset({_S.STABILIZATION, _S.ABORT_MISSION}),
    _S.STABILIZATION: frozenset({_S.DIVING, _S.SAFE_HOLD, _S.ABORT_MISSION}),
    _S.DIVING: frozenset({_S.PIPELINE_SEARCH, _S.SAFE_HOLD, _S.ABORT_MISSION}),
    _S.PIPELINE_SEARCH: frozenset({_S.PIPELINE_ACQUIRE, _S.SAFE_HOLD, _S.ABORT_MISSION}),
    _S.PIPELINE_ACQUIRE: frozenset({
        _S.PIPELINE_FOLLOW, _S.PIPELINE_LOST, _S.SAFE_HOLD, _S.ABORT_MISSION}),
    _S.PIPELINE_FOLLOW: frozenset({
        _S.INSPECTION, _S.PIPELINE_LOST, _S.MISSION_COMPLETE, _S.SAFE_HOLD, _S.ABORT_MISSION}),
    _S.INSPECTION: frozenset({
        _S.PIPELINE_FOLLOW, _S.PIPELINE_LOST, _S.MISSION_COMPLETE, _S.SAFE_HOLD,
        _S.ABORT_MISSION}),
    _S.PIPELINE_LOST: frozenset({_S.REACQUIRE_PIPELINE, _S.SAFE_HOLD, _S.ABORT_MISSION}),
    _S.REACQUIRE_PIPELINE: frozenset({
        _S.PIPELINE_ACQUIRE, _S.PIPELINE_SEARCH, _S.SAFE_HOLD, _S.ABORT_MISSION}),
    _S.SAFE_HOLD: frozenset({
        _S.STABILIZATION, _S.PIPELINE_SEARCH, _S.REACQUIRE_PIPELINE, _S.ABORT_MISSION}),
    _S.MISSION_COMPLETE: frozenset(),
    _S.ABORT_MISSION: frozenset(),
}
"""Allowed changes of the state: from -> to.  Staying in a state is always allowed.

The specification gives the order of MAIN_SEQUENCE and only the names of the RECOVERY_STATES.  The
arrows to and from the recovery states, and the way back from INSPECTION to PIPELINE_FOLLOW, were
derived from the meaning of the states.  To change them, edit this table; nothing else depends on
single arrows."""


def is_allowed(current: MissionState, wanted: MissionState) -> bool:
    """Return True when the state may change from current to wanted (or stay the same)."""
    return wanted is current or wanted in TRANSITIONS[current]


@dataclass(frozen=True)
class TransitionRecord:
    """One change of the mission state."""

    time: float
    """ROS time of the change [s]."""
    previous: MissionState
    """State before."""
    current: MissionState
    """State after."""
    reason: str
    """Why the state was changed."""


class MissionStateMachine:
    """
    Hold the mission state and accept only the changes listed in TRANSITIONS.

    The class makes no decisions.
    """

    def __init__(self, now: float) -> None:
        """
        Start in DEPLOYMENT.

        :param now: ROS time [s].
        """
        self._state = MissionState.DEPLOYMENT
        self._since = now
        self._history: list[TransitionRecord] = []

    @property
    def state(self) -> MissionState:
        """Return the present state."""
        return self._state

    @property
    def finished(self) -> bool:
        """Return True in an end state, which can only be left with `restart`."""
        return not TRANSITIONS[self._state]

    @property
    def history(self) -> tuple[TransitionRecord, ...]:
        """Return all changes since the start, the oldest one first."""
        return tuple(self._history)

    def time_in_state(self, now: float) -> float:
        """Return the time since the last change of the state [s]."""
        return max(0.0, now - self._since)

    def request(self, wanted: MissionState, now: float, reason: str = '') -> bool:
        """
        Change the state when the table allows it.

        :param wanted: new state; the present state is accepted and changes nothing.
        :param now: ROS time [s].
        :param reason: text for the history and the log.
        :return: False when the change is not allowed; the state stays as it was.
        """
        if not is_allowed(self._state, wanted):
            return False
        if wanted is not self._state:
            self._enter(wanted, now, reason)
        return True

    def restart(self, now: float, reason: str = 'restart') -> None:
        """
        Go back to DEPLOYMENT from any state.

        This is meant for an operator, not for the mission logic.  No topic or service calls it
        yet; starting the node again has the same effect.
        """
        self._enter(MissionState.DEPLOYMENT, now, reason)

    def _enter(self, state: MissionState, now: float, reason: str) -> None:
        """Set the state and write the history."""
        self._history.append(TransitionRecord(now, self._state, state, reason))
        self._state = state
        self._since = now


@dataclass(frozen=True)
class MissionParameters:
    """
    Settings, ROS parameters `mission.*`.

    Fields may be added or changed: navigation_node declares one ROS parameter for every field.
    The numbers are starting points for the simulation (assumptions), not limits of the real hull.
    """

    enabled: bool = True
    """False = navigation_node never calls the mission logic."""
    working_altitude: float = 1.5
    """Height above the bottom at which the search begins [m] (assumption)."""
    max_depth: float = 40.0
    """Largest depth allowed in the mission [m] (assumption)."""
    min_altitude: float = 0.6
    """Smallest height above the bottom allowed in the mission [m] (assumption)."""
    time_limit_s: float = 1800.0
    """Longest duration of the mission [s] (assumption)."""
    lost_timeout_s: float = 2.0
    """Time without a pipeline measurement after which the pipeline counts as lost [s]
    (assumption)."""
    reacquire_time_limit_s: float = 60.0
    """Longest duration of the search near the place where the pipeline was lost [s]
    (assumption)."""


@dataclass(frozen=True)
class MissionInputs:
    """Everything the mission logic may base a decision on."""

    now: float
    """ROS time [s]."""
    state: MissionState
    """Present state."""
    time_in_state: float
    """Time since the last change of the state [s]."""
    mode: str
    """Operating mode, one of MODES.  Only in AUTO do the commands of the mission reach the
    thrusters."""
    sensors: SensorSnapshot
    """Newest sensor samples, `sensors.usable(name)` tells whether one may be used."""
    estimate: StateEstimate | None
    """State of the vehicle, None when there is no estimate."""
    guidance: GuidanceResult | None
    """Last result of the running guidance module, None when none is running."""


@dataclass(frozen=True)
class MissionDecision:
    """Output of the mission logic for one step."""

    state: MissionState
    """Wanted state, the present one to stay.  When the table does not allow the change, the node
    ignores the whole decision, sends no command and writes the reason to the log."""
    guidance: GuidanceModule = GuidanceModule.NONE
    """Guidance module that runs from now on."""
    command: GuidanceCommand | None = None
    """Simple motion sent when no guidance module is chosen; None = no command."""
    reason: str = ''
    """Why the state changes, for the log."""

    def check(self) -> None:
        """Raise an exception when a field has a wrong type or the command is not finite."""
        if not isinstance(self.state, MissionState):
            raise TypeError(f'MissionDecision.state is {self.state!r}, not a MissionState')
        if not isinstance(self.guidance, GuidanceModule):
            raise TypeError(
                f'MissionDecision.guidance is {self.guidance!r}, not a GuidanceModule')
        check_command(self.command, 'MissionDecision.command')


class MissionLogic:
    """
    Decide on the mission state and on the guidance module.

    TODO(student): write `decide`.  A correct implementation must handle

    - every state of the table, and each of its possible ends (reached, time limit, fault),
    - `mode` other than AUTO: a pilot is flying, the mission must not continue unnoticed,
    - silent or invalid sensors and a missing state estimate,
    - measurements that change from one image to the next: no jumping between two states,
    - limits of depth, height above the bottom and time,
    - end states: nothing may start the vehicle again by itself.
    """

    def __init__(self, parameters: MissionParameters) -> None:
        """
        Keep the settings.

        :param parameters: settings of the mission.
        """
        self.parameters = parameters

    def decide(self, inputs: MissionInputs) -> MissionDecision:
        """
        Make one decision, called at the rate of the node (20 Hz).

        :param inputs: present state, operating mode, sensors, estimate, result of the guidance.
        :return: wanted state and guidance module.
        """
        raise NotImplementedError('TODO(student): MissionLogic.decide')
