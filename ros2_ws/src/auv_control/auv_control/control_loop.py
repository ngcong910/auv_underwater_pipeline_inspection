"""
One control step without ROS: choose the command, compute the wrench, allocate it, protect.

control_node.py only translates between ROS messages and this module, so everything that decides
about thrust can be tested on any computer.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import traceback
from typing import Mapping, Protocol, Sequence

from auv_control.safety import (all_finite, CommandWatchdog, EmergencyStop, MODE_AUTO, MODE_IDLE,
                                MODE_MANUAL, MODE_TEST, ModeSupervisor, saturate, SlewRateLimiter)
from auv_control.thruster_allocation import ThrusterAllocation
from auv_control.vehicle_state import MotionCommand, StateTracker, VehicleState

LEVEL_OK = 0
LEVEL_WARN = 1
LEVEL_ERROR = 2

DISABLED = 'disabled'
READY = 'enabled, waiting'
ACTIVE = 'enabled, active'
NOT_IMPLEMENTED = 'enabled, NOT IMPLEMENTED (contributes nothing)'
FAILED = 'enabled, FAILED'

IDLE_REASON = 'mode IDLE'

LONGEST_STEP = 0.1
"""Largest time step given to the controllers [s], also after a pause of the process."""


class Controller(Protocol):
    """Interface of the student's controllers, see attitude_controller.py."""

    def reset(self, state: VehicleState) -> None:
        """Prepare to take over control."""

    def update(self, command: MotionCommand, state: VehicleState, dt: float) -> Sequence[float]:
        """Return [Fx, Fy, Fz, Mx, My, Mz] to add to the open-loop wrench."""


@dataclass(frozen=True)
class ControlSettings:
    """Settings of the control step; vectors are ordered surge, sway, heave, roll, pitch, yaw."""

    open_loop_gain: Sequence[float]
    """Force per wanted velocity [N/(m/s)] and moment per wanted rate [N m/(rad/s)]."""
    max_velocity: Sequence[float]
    """Largest accepted command [m/s, rad/s]."""
    max_wrench: Sequence[float]
    """Largest force [N] and moment [N m] sent to the allocation."""
    max_force_rate: float = 60.0
    """Largest change of the force of one thruster [N/s]."""
    command_timeout: float = 0.5
    """Largest age of the command of the active mode [s]."""
    mode_timeout: float = 2.0
    """Largest age of the mode message [s], 0 = no limit."""
    period: float = 0.02
    """Nominal time between two steps [s]."""

    def __post_init__(self) -> None:
        """Refuse settings that cannot work."""
        for name in ('open_loop_gain', 'max_velocity', 'max_wrench'):
            values = getattr(self, name)
            if len(values) != 6 or not all_finite(values) or min(values) < 0.0:
                raise ValueError(f'{name} needs six numbers >= 0')
        for name in ('max_force_rate', 'command_timeout', 'period'):
            if not 0.0 < getattr(self, name) < math.inf:
                raise ValueError(f'{name} must be a positive number')
        if not 0.0 <= self.mode_timeout < math.inf:
            raise ValueError('mode_timeout must be a number >= 0, 0 = no limit')


@dataclass(frozen=True)
class ControlOutput:
    """Result of one control step."""

    setpoints: tuple[float, ...]
    """Commands T1..T8 in [-1, 1]."""
    wrench: tuple[float, ...]
    """Force [N] and moment [N m] these commands ask from the thrusters, body FRD, about the CG."""
    saturation_ratio: float
    """Needed force of the most loaded thruster divided by its limit; above 1 = scaled down."""
    mode: str
    """Operating mode in force."""
    stop_reason: str
    """Why all commands are zero; empty while the thrusters follow a command."""


@dataclass
class StatusReport:
    """Content of one diagnostic message."""

    level: int
    message: str
    values: dict[str, str] = field(default_factory=dict)


@dataclass
class _Command:
    """Latest numbers of one command topic."""

    topic: str
    watchdog: CommandWatchdog
    values: tuple[float, ...] = (0.0,) * 6


@dataclass
class _Slot:
    """One controller of the student and what is known about it."""

    name: str
    controller: Controller | None
    state: str
    needs_reset: bool = True


class ControlLoop:
    """
    Everything between the command topics and the eight thruster commands.

    IDLE gives zeros.  MANUAL and AUTO use the wanted velocity: open_loop_gain * velocity plus the
    output of the enabled controllers.  TEST sends a wrench straight to the allocation.
    An emergency stop, an old command, an old mode or a number that is not finite gives zeros.
    """

    def __init__(self, allocation: ThrusterAllocation, settings: ControlSettings,
                 tracker: StateTracker, controllers: Mapping[str, Controller | None]) -> None:
        """
        Start stopped: no mode, no command.

        :param allocation: thruster model.
        :param settings: gains and limits.
        :param tracker: source of the feedback for the controllers.
        :param controllers: name -> controller, None for a controller that is switched off.
        """
        self.allocation = allocation
        self.settings = settings
        self.tracker = tracker
        self.modes = ModeSupervisor(settings.mode_timeout)
        self.estop = EmergencyStop()
        self._commands = {
            mode: _Command(topic, CommandWatchdog(settings.command_timeout))
            for mode, topic in ((MODE_MANUAL, 'manual command'), (MODE_AUTO, 'automatic command'),
                                (MODE_TEST, 'test wrench'))}
        self._slots = [_Slot(name, controller, DISABLED if controller is None else READY)
                       for name, controller in controllers.items()]
        self._limiter = SlewRateLimiter(settings.max_force_rate, len(allocation.thrusters))
        self._last_step: float | None = None
        self._last_mode = MODE_IDLE
        self._notes: deque[tuple[int, str]] = deque(maxlen=20)
        self._output = self._stopped(MODE_IDLE, 'not started')
        self._peak_ratio = 0.0

    # ---------------------------------------------------------------- inputs
    def set_mode(self, text: str, now: float) -> None:
        """Take a mode message."""
        before = self.modes.requested
        if not self.modes.request(text, now) and self.modes.requested != before:
            self._note(LEVEL_WARN, f'unknown operating mode "{text}", treated as IDLE')

    def set_command(self, mode: str, values: Sequence[float], now: float) -> None:
        """
        Take the command that belongs to a mode.

        :param mode: MANUAL or AUTO: velocity [m/s, rad/s]; TEST: wrench [N, N m].
        :param values: six numbers, body FRD.
        :param now: current time [s].
        """
        command = self._commands[mode]
        command.values = tuple(float(value) for value in values)
        command.watchdog.feed(now)

    def trigger_stop(self, reason: str) -> None:
        """Activate the emergency stop."""
        if self.estop.trigger(reason):
            self._note(LEVEL_ERROR, f'EMERGENCY STOP: {reason}')

    def reset_stop(self) -> tuple[bool, str]:
        """Release the emergency stop; return the answer of the reset service."""
        if not self.estop.reset():
            return True, 'emergency stop was not active'
        for command in self._commands.values():
            command.watchdog.clear()
        for slot in self._slots:
            if slot.state == FAILED:
                slot.state = READY
        self.modes.lock()
        self._note(LEVEL_WARN, 'emergency stop released')
        return True, 'emergency stop released; select IDLE or MANUAL before AUTO or TEST'

    # ---------------------------------------------------------------- one step
    def step(self, now: float) -> ControlOutput:
        """Compute the thruster commands for the time now."""
        dt = self.settings.period if self._last_step is None else now - self._last_step
        dt = min(dt, LONGEST_STEP) if dt > 0.0 else self.settings.period
        self._last_step = now
        mode, note = self.modes.current(now)
        if mode != self._last_mode:
            self._pause_controllers()
            self._last_mode = mode
        wrench, reason = self._wanted_wrench(mode, note, now, dt)
        if not reason and not all_finite(wrench):
            reason = 'the computed wrench is not finite'
        output = self._stopped(mode, reason) if reason else self._driven(mode, wrench, dt)
        self._note_change(output)
        self._output = output
        return output

    def _driven(self, mode: str, wrench: Sequence[float], dt: float) -> ControlOutput:
        """Turn a finite wrench into thruster commands."""
        result = self.allocation.solve(saturate(wrench, self.settings.max_wrench))
        forces = self._limiter.step(result.forces.tolist(), dt)
        setpoints = self.allocation.force_to_setpoint(forces).tolist()
        if not all_finite(setpoints):
            return self._stopped(mode, 'the computed thruster commands are not finite')
        self._peak_ratio = max(self._peak_ratio, result.saturation_ratio)
        return ControlOutput(
            tuple(setpoints), tuple(self.allocation.wrench_from_forces(forces).tolist()),
            result.saturation_ratio, mode, '')

    def _wanted_wrench(self, mode: str, note: str, now: float,
                       dt: float) -> tuple[Sequence[float], str]:
        """Return the wrench of the active mode, or the reason for zero output."""
        nothing = (0.0,) * 6
        if self.estop.active:
            return nothing, f'emergency stop: {self.estop.reason}'
        if mode == MODE_IDLE:
            return nothing, note or IDLE_REASON
        command = self._commands[mode]
        if not command.watchdog.is_fresh(now):
            limit = command.watchdog.timeout
            return nothing, (f'no {command.topic} received'
                             if math.isinf(command.watchdog.age(now))
                             else f'{command.topic} is older than {limit:g} s')
        if not all_finite(command.values):
            return nothing, f'{command.topic} contains NaN or infinite numbers'
        if mode == MODE_TEST:
            return command.values, ''
        velocity = saturate(command.values, self.settings.max_velocity)
        wrench = [gain * value for gain, value in zip(self.settings.open_loop_gain, velocity)]
        state = self.tracker.state(now)
        for slot in self._slots:
            part, reason = self._run(slot, MotionCommand(*velocity), state, dt)
            if reason:
                return nothing, reason
            wrench = [total + value for total, value in zip(wrench, part)]
        return wrench, ''

    def _run(self, slot: _Slot, command: MotionCommand, state: VehicleState,
             dt: float) -> tuple[Sequence[float], str]:
        """Call one controller; return its wrench, or the reason for zero output."""
        nothing = (0.0,) * 6
        if slot.controller is None or slot.state == NOT_IMPLEMENTED:
            return nothing, ''
        try:
            if slot.needs_reset:
                slot.controller.reset(state)
                slot.needs_reset = False
            part = [float(value) for value in slot.controller.update(command, state, dt)]
            if len(part) != 6:
                raise ValueError(f'update() returned {len(part)} numbers instead of 6')
        except NotImplementedError as error:
            slot.state = NOT_IMPLEMENTED
            self._note(LEVEL_WARN, f'{slot.name} is enabled but not available: {error}')
            return nothing, ''
        except Exception as error:
            # A bug in one controller must neither stop the node nor leave the vehicle moving.
            slot.state = FAILED
            self._note(LEVEL_ERROR, f'{slot.name} raised an exception:\n{traceback.format_exc()}')
            self.trigger_stop(f'{slot.name} failed: {type(error).__name__}: {error}')
            return nothing, f'emergency stop: {self.estop.reason}'
        if not all_finite(part):
            return nothing, f'{slot.name} returned NaN or infinite numbers (invalid feedback?)'
        slot.state = ACTIVE
        return part, ''

    def _stopped(self, mode: str, reason: str) -> ControlOutput:
        """Return zero output at once and let the controllers start again later."""
        self._limiter.reset()
        self._pause_controllers()
        zeros = (0.0,) * len(self.allocation.thrusters)
        return ControlOutput(zeros, (0.0,) * 6, 0.0, mode, reason)

    def _pause_controllers(self) -> None:
        """Ask for a reset() before the next update() of every controller."""
        for slot in self._slots:
            slot.needs_reset = True
            if slot.state == ACTIVE:
                slot.state = READY

    # ---------------------------------------------------------------- reports
    def take_notes(self) -> list[tuple[int, str]]:
        """Return the messages for the log since the last call as (level, text)."""
        notes = list(self._notes)
        self._notes.clear()
        return notes

    def status(self, now: float) -> StatusReport:
        """Describe the last step for the status topic."""
        output = self._output
        values = {
            'mode': output.mode,
            'mode_requested': self.modes.requested,
            'mode_age_s': _age(self.modes.age(now)),
            'estop_active': _yes(self.estop.active),
            'estop_reason': self.estop.reason,
            'output_zero_reason': output.stop_reason,
            'saturation_ratio': f'{self._peak_ratio:.2f}',
            'feedback_source': self.tracker.source,
        }
        for command in self._commands.values():
            values[command.topic.replace(' ', '_') + '_age_s'] = _age(command.watchdog.age(now))
        for name in self.tracker.inputs:
            fresh = self.tracker.freshness.is_fresh(name, now)
            age = _age(self.tracker.freshness.age(name, now))
            values[f'feedback_{name}'] = ('ok' if fresh else 'STALE') + f', age {age} s'
        for slot in self._slots:
            values[slot.name] = slot.state
        level, message = _summary(output)
        waiting = [slot.name for slot in self._slots if slot.state == NOT_IMPLEMENTED]
        if self.estop.active:
            level, message = LEVEL_ERROR, f'EMERGENCY STOP: {self.estop.reason}'
        elif waiting and not output.stop_reason:
            level, message = LEVEL_WARN, f'{message}; not implemented: ' + ', '.join(waiting)
        elif self._peak_ratio > 1.0:
            level, message = LEVEL_WARN, f'{message}; saturated, all forces scaled down'
        self._peak_ratio = 0.0
        return StatusReport(level, message, values)

    def _note_change(self, output: ControlOutput) -> None:
        """Log when the thrusters start, stop, or stay at zero for another reason."""
        if _summary(output) != _summary(self._output) and not self.estop.active:
            self._note(*_summary(output))

    def _note(self, level: int, text: str) -> None:
        """Remember a message for the log."""
        self._notes.append((level, text))


def _summary(output: ControlOutput) -> tuple[int, str]:
    """Describe an output in one line that stays the same while nothing changes."""
    if not output.stop_reason:
        return LEVEL_OK, f'{output.mode}: thrusters follow the command'
    level = LEVEL_OK if output.stop_reason == IDLE_REASON else LEVEL_WARN
    return level, f'thrusters at zero: {output.stop_reason}'


def _age(seconds: float) -> str:
    """Format an age for the status topic."""
    return 'never' if math.isinf(seconds) else f'{seconds:.2f}'


def _yes(value: bool) -> str:
    """Format a truth value for the status topic."""
    return 'true' if value else 'false'
