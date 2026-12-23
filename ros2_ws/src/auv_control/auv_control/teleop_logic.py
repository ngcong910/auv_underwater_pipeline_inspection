"""
Keyboard logic of the teleoperation node (pure Python: no ROS, no terminal).

A terminal reports key presses only, never releases.  A motion key therefore holds its command for
`key_timeout` and the command drops to zero when the key is not repeated.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from auv_control.safety import all_finite, MODE_AUTO, MODE_MANUAL

HELP = """\
  W / S   forward / backward              +  /  -   faster / slower
  A / D   turn left / right               Space     stop the horizontal motion
  Q / E   sideways left / right           Esc       EMERGENCY STOP
  R / F   up / down                       M         MANUAL <-> AUTO
  L       lights on / off                 N         capture one dataset sample
  V       observer camera                 C         continuous recording on / off
  Ctrl+C  quit (thrusters go to zero)
"""

ESCAPE_KEY = 'ESC'
_ESCAPE = 0x1b

LONGEST_KEY = 3.0
"""Largest accepted `key_timeout` [s]: the vehicle must not drive on long after a key press."""

SURGE, SWAY, HEAVE, YAW = range(4)
MOTION_KEYS = {
    'w': (SURGE, 1.0), 's': (SURGE, -1.0),
    'e': (SWAY, 1.0), 'q': (SWAY, -1.0),
    'f': (HEAVE, 1.0), 'r': (HEAVE, -1.0),
    'd': (YAW, 1.0), 'a': (YAW, -1.0),
}
"""Key -> (axis, sign) in the body frame FRD: right, down and turning right are positive."""

ACTION_NONE = ''
ACTION_MOVE = 'move'
ACTION_REFUSED = 'refused'
ACTION_SPEED = 'speed'
ACTION_LIGHTS = 'lights'
ACTION_CAPTURE = 'capture'
ACTION_RECORD = 'record'
ACTION_MODE = 'mode'
ACTION_VIEW = 'view'
ACTION_STOP = 'emergency stop'


@dataclass(frozen=True)
class TeleopSettings:
    """Settings of the keyboard."""

    speed_levels: tuple[float, ...] = (0.10, 0.30, 0.50, 0.75, 1.00)
    """Speeds selected with + and - [m/s]."""
    start_level: int = 1
    """Index of the first speed."""
    yaw_rate_per_speed: float = 1.0
    """Yaw rate for a speed level of 1 m/s [rad/s]."""
    key_timeout: float = 0.6
    """Time a motion key stays active [s], longer than the delay before a held key repeats."""
    observer_views: tuple[str, ...] = ('follow', 'side', 'top', 'free')
    """Names sent on /auv/ui/observer_view."""

    def __post_init__(self) -> None:
        """Refuse settings that cannot work."""
        if not self.speed_levels or not all_finite(self.speed_levels) \
                or min(self.speed_levels) <= 0.0:
            raise ValueError('speed_levels must contain positive numbers')
        if not 0 <= self.start_level < len(self.speed_levels):
            raise ValueError('start_level must be an index of speed_levels')
        if not all_finite([self.yaw_rate_per_speed]) or self.yaw_rate_per_speed < 0.0:
            raise ValueError('yaw_rate_per_speed must be a number >= 0')
        if not 0.0 < self.key_timeout <= LONGEST_KEY:
            raise ValueError(f'key_timeout must be positive and not above {LONGEST_KEY:g} s')
        if not self.observer_views:
            raise ValueError('observer_views must not be empty')


@dataclass(frozen=True)
class TeleopState:
    """Everything the keyboard has switched so far."""

    level: int = 1
    """Index of the selected speed."""
    mode: str = MODE_MANUAL
    lights_on: bool = True
    """The simulator starts with the lights switched on."""
    recording: bool = False
    view: int = 0
    """Index of the observer view."""
    direction: tuple[float, ...] = (0.0,) * 4
    """-1, 0 or +1 for surge, sway, heave, yaw."""
    pressed_at: tuple[float, ...] = (0.0,) * 4
    """Time of the last key press of each axis [s]."""


def split_keys(data: bytes) -> tuple[list[str], bytes]:
    """
    Cut the bytes of a terminal into keys.

    Arrow, function, Home, Delete, ... keys arrive as several bytes that begin with the byte of the
    Escape key.  They are recognised and dropped, so an arrow key never becomes an emergency stop.
    Escape followed by any other key counts as Escape: a wrong stop is safe, a missed one is not.

    :param data: bytes in the order they were received.
    :return: keys (one character, or ESCAPE_KEY) and the bytes at the end that may still become a
        longer sequence.
    """
    keys: list[str] = []
    position = 0
    while position < len(data):
        if data[position] == _ESCAPE:
            length = _sequence_length(data[position:])
            if length == 0:
                return keys, data[position:]
            if length == 1:
                keys.append(ESCAPE_KEY)
            position += length
            continue
        if 0x20 <= data[position] < 0x7f:  # other bytes: control keys, parts of accented letters
            keys.append(chr(data[position]))
        position += 1
    return keys, b''


def _sequence_length(data: bytes) -> int:
    """Return the length of the first sequence, 1 = Escape key alone, 0 = cannot tell yet."""
    if len(data) == 1:
        return 0
    if data[1:2] == b'O':  # ESC O x: arrow keys in application mode, F1..F4
        if len(data) == 2:
            return 0
        return 3 if 0x40 <= data[2] <= 0x7e else 1
    if data[1:2] != b'[':
        return 1
    if data[2:3] == b'[':  # ESC [ [ x: F1..F5 on the Linux console
        return 4 if len(data) > 3 else 0
    for index in range(2, len(data)):  # ESC [ numbers final byte
        if 0x40 <= data[index] <= 0x7e:
            return index + 1
        if not 0x20 <= data[index] <= 0x3f:
            return 1
    return 0


class KeyReader:
    """Turn chunks of terminal input into keys; decides about a lone Escape byte by waiting."""

    def __init__(self, escape_delay: float = 0.05) -> None:
        """
        Start with an empty buffer.

        :param escape_delay: time after which an Escape byte without followers is the Escape key
            [s].  The bytes of an arrow key arrive together.
        """
        self.escape_delay = escape_delay
        self._buffer = b''
        self._since = 0.0

    def read(self, data: bytes, now: float) -> list[str]:
        """Take new bytes, b'' when nothing was typed, and return the finished keys."""
        if data:
            self._buffer += data
            self._since = now
        keys, self._buffer = split_keys(self._buffer)
        if self._buffer and now - self._since >= self.escape_delay:
            rest, self._buffer = split_keys(self._buffer[1:])
            keys += [ESCAPE_KEY, *rest]
        return keys


def press(state: TeleopState, key: str, now: float,
          settings: TeleopSettings) -> tuple[TeleopState, str]:
    """
    Apply one key.

    :param state: state before the key.
    :param key: character (upper or lower case) or ESCAPE_KEY.
    :param now: current time [s].
    :param settings: speeds and times.
    :return: new state and the action the node has to carry out, one of ACTION_*.
    """
    if key == ESCAPE_KEY:
        return replace(state, mode=MODE_MANUAL, direction=(0.0,) * 4), ACTION_STOP
    letter = key.lower()
    if letter in MOTION_KEYS:
        if state.mode != MODE_MANUAL:
            return state, ACTION_REFUSED
        axis, sign = MOTION_KEYS[letter]
        return replace(state, direction=_changed(state.direction, axis, sign),
                       pressed_at=_changed(state.pressed_at, axis, now)), ACTION_MOVE
    if key == ' ':
        if state.mode != MODE_MANUAL:
            return state, ACTION_REFUSED
        heave_only = tuple(value if axis == HEAVE else 0.0
                           for axis, value in enumerate(state.direction))
        return replace(state, direction=heave_only), ACTION_MOVE
    if key in '+=':
        level = min(state.level + 1, len(settings.speed_levels) - 1)
        return replace(state, level=level), ACTION_SPEED
    if key in '-_':
        return replace(state, level=max(state.level - 1, 0)), ACTION_SPEED
    if letter == 'l':
        return replace(state, lights_on=not state.lights_on), ACTION_LIGHTS
    if letter == 'n':
        return state, ACTION_CAPTURE
    if letter == 'c':
        return replace(state, recording=not state.recording), ACTION_RECORD
    if letter == 'm':
        mode = MODE_AUTO if state.mode == MODE_MANUAL else MODE_MANUAL
        return replace(state, mode=mode, direction=(0.0,) * 4), ACTION_MODE
    if letter == 'v':
        return replace(state, view=(state.view + 1) % len(settings.observer_views)), ACTION_VIEW
    return state, ACTION_NONE


def velocity(state: TeleopState, now: float,
             settings: TeleopSettings) -> tuple[float, float, float, float, float, float]:
    """
    Return the wanted body velocity for the time now.

    :param state: state of the keyboard.
    :param now: current time [s].
    :param settings: speeds and times.
    :return: surge, sway, heave [m/s] and roll, pitch, yaw rate [rad/s], body FRD.
    """
    speed = settings.speed_levels[state.level]
    surge, sway, heave, yaw = (
        sign * speed if now - since <= settings.key_timeout else 0.0
        for sign, since in zip(state.direction, state.pressed_at))
    return surge, sway, heave, 0.0, 0.0, yaw * settings.yaw_rate_per_speed


class StopConfirmation:
    """
    Follow an emergency stop from the key press to its release.

    The request is repeated until the control node confirms it.  After the release the request is
    taken back, otherwise a control node that starts later would still receive it.
    """

    def __init__(self) -> None:
        """Start without a request."""
        self.requested = False
        self.confirmed = False

    def request(self) -> None:
        """Note that Escape was pressed."""
        self.requested = True
        self.confirmed = False

    def on_status(self, active: bool) -> bool:
        """
        Take the state reported by the control node.

        :param active: True while the control node holds the emergency stop.
        :return: True once, when the stop was released.
        """
        if not self.requested:
            return False
        if active:
            self.confirmed = True
            return False
        released = self.confirmed
        if released:
            self.requested = self.confirmed = False
        return released


def _changed(values: tuple[float, ...], index: int, value: float) -> tuple[float, ...]:
    """Return the tuple with one element replaced."""
    return values[:index] + (value,) + values[index + 1:]
