"""Tests of the keyboard logic."""

import math
import unittest

from auv_control import teleop_logic as logic
from auv_control.safety import MODE_AUTO, MODE_MANUAL
from auv_control.teleop_logic import ESCAPE_KEY, KeyReader, split_keys, TeleopSettings, TeleopState

SETTINGS = TeleopSettings()

SPECIAL_KEYS = {
    'arrow up': b'\x1b[A', 'arrow down': b'\x1b[B', 'arrow right': b'\x1b[C',
    'arrow left': b'\x1b[D', 'arrow up, application mode': b'\x1bOA',
    'arrow left, application mode': b'\x1bOD', 'ctrl + arrow': b'\x1b[1;5D',
    'shift + arrow (rxvt)': b'\x1b[a', 'home': b'\x1b[H', 'end': b'\x1b[4~', 'delete': b'\x1b[3~',
    'page up': b'\x1b[5~', 'F1': b'\x1bOP', 'F5': b'\x1b[15~', 'F12': b'\x1b[24~',
    'F1 on the Linux console': b'\x1b[[A', 'F4 on the Linux console': b'\x1b[[D',
    'window gets the focus': b'\x1b[I', 'mouse': b'\x1b[<0;10;20M',
}


def type_keys(text, state=None, now=0.0):
    """Press several keys at the same time stamp."""
    state = state or TeleopState()
    actions = []
    for key in text:
        state, action = logic.press(state, key, now, SETTINGS)
        actions.append(action)
    return state, actions


class TestSplitKeys(unittest.TestCase):
    """Bytes of the terminal -> keys."""

    def test_letters(self):
        """Printable characters are passed on in order."""
        self.assertEqual(split_keys(b'wWa +-='), (list('wWa +-='), b''))

    def test_special_keys_are_never_escape(self):
        """No arrow or function key gives a key, above all not Escape."""
        for name, data in SPECIAL_KEYS.items():
            with self.subTest(name):
                self.assertEqual(split_keys(data), ([], b''))
                self.assertEqual(split_keys(b'w' + data + b's'), (['w', 's'], b''))

    def test_special_keys_in_pieces(self):
        """A sequence that arrives byte by byte is recognised as well."""
        for name, data in SPECIAL_KEYS.items():
            with self.subTest(name):
                reader = KeyReader(0.05)
                keys = []
                for index in range(len(data)):
                    keys += reader.read(data[index:index + 1], index * 0.01)
                keys += reader.read(b'', 1.0)
                self.assertEqual(keys, [])

    def test_repeated_arrow(self):
        """A held arrow key gives nothing either."""
        self.assertEqual(split_keys(b'\x1b[A' * 50), ([], b''))

    def test_escape_followed_by_a_key(self):
        """Escape and the next key in one chunk are two keys: a stop is never lost."""
        self.assertEqual(split_keys(b'\x1bw'), ([ESCAPE_KEY, 'w'], b''))
        self.assertEqual(split_keys(b'\x1b\x1b[A'), ([ESCAPE_KEY], b''))
        self.assertEqual(split_keys(b'\x1b\r'), ([ESCAPE_KEY], b''))

    def test_other_bytes(self):
        """Control characters and accented letters (Vietnamese input method) are ignored."""
        self.assertEqual(split_keys('đưa\t\r\n\x7f'.encode()), (['a'], b''))


class TestKeyReader(unittest.TestCase):
    """The Escape key needs a short waiting time."""

    def test_lone_escape(self):
        """Escape is reported after the delay, once."""
        reader = KeyReader(0.05)
        self.assertEqual(reader.read(b'\x1b', 0.0), [])
        self.assertEqual(reader.read(b'', 0.04), [])
        self.assertEqual(reader.read(b'', 0.05), [ESCAPE_KEY])
        self.assertEqual(reader.read(b'', 0.10), [])

    def test_two_escapes(self):
        """The second press makes the first one certain at once."""
        reader = KeyReader(0.05)
        self.assertEqual(reader.read(b'\x1b\x1b', 0.0), [ESCAPE_KEY])
        self.assertEqual(reader.read(b'', 0.1), [ESCAPE_KEY])

    def test_unfinished_sequence(self):
        """Escape followed by a bracket and nothing else is a stop."""
        reader = KeyReader(0.05)
        self.assertEqual(reader.read(b'\x1b[', 0.0), [])
        self.assertEqual(reader.read(b'', 0.1), [ESCAPE_KEY, '['])


class TestMotion(unittest.TestCase):
    """Motion keys -> wanted velocity."""

    def test_directions(self):
        """Signs follow the body frame FRD: right, down and a right turn are positive."""
        speed = SETTINGS.speed_levels[1]
        expected = {'w': (0, speed), 's': (0, -speed), 'e': (1, speed), 'q': (1, -speed),
                    'f': (2, speed), 'r': (2, -speed), 'd': (5, speed), 'a': (5, -speed)}
        for key, (axis, value) in expected.items():
            for letter in (key, key.upper()):
                state, actions = type_keys(letter)
                self.assertEqual(actions, [logic.ACTION_MOVE])
                wanted = [0.0] * 6
                wanted[axis] = value
                self.assertEqual(list(logic.velocity(state, 0.0, SETTINGS)), wanted)

    def test_keys_combine_and_replace(self):
        """Different axes add up, the opposite key replaces."""
        state, _ = type_keys('wd')
        self.assertEqual(logic.velocity(state, 0.0, SETTINGS), (0.3, 0.0, 0.0, 0.0, 0.0, 0.3))
        state, _ = type_keys('ws')
        self.assertEqual(logic.velocity(state, 0.0, SETTINGS)[0], -0.3)

    def test_decay(self):
        """Without a new key press each axis goes back to zero after the timeout."""
        state, _ = type_keys('w', now=0.0)
        state, _ = type_keys('d', state, now=0.4)
        self.assertEqual(logic.velocity(state, 0.6, SETTINGS), (0.3, 0.0, 0.0, 0.0, 0.0, 0.3))
        self.assertEqual(logic.velocity(state, 0.7, SETTINGS), (0.0, 0.0, 0.0, 0.0, 0.0, 0.3))
        self.assertEqual(logic.velocity(state, 1.1, SETTINGS), (0.0,) * 6)

    def test_held_key_has_no_gap(self):
        """The default timeout bridges the 0.5 s before a held key starts to repeat."""
        state, _ = type_keys('w', now=0.0)
        self.assertGreater(logic.velocity(state, 0.5, SETTINGS)[0], 0.0)

    def test_space(self):
        """Space stops surge, sway and yaw; the vertical motion goes on until its timeout."""
        state, _ = type_keys('wedf ')
        self.assertEqual(logic.velocity(state, 0.0, SETTINGS), (0.0, 0.0, 0.3, 0.0, 0.0, 0.0))

    def test_space_in_automatic_mode(self):
        """Space cannot stop the automatic motion, so the pilot must be told what does."""
        state = TeleopState(mode=MODE_AUTO)
        self.assertEqual(logic.press(state, ' ', 0.0, SETTINGS), (state, logic.ACTION_REFUSED))

    def test_speed_levels(self):
        """Plus and minus walk through the levels and stop at the ends."""
        state, _ = type_keys('+=')
        self.assertEqual(SETTINGS.speed_levels[state.level], 0.75)
        state, _ = type_keys('+' * 10)
        self.assertEqual(SETTINGS.speed_levels[state.level], 1.0)
        state, _ = type_keys('-_' * 10)
        self.assertEqual(SETTINGS.speed_levels[state.level], 0.1)

    def test_automatic_mode_refuses_motion_keys(self):
        """In AUTO the motion keys change nothing, M gives the control back at zero speed."""
        state, _ = type_keys('wm')
        self.assertEqual(state.mode, MODE_AUTO)
        after, actions = type_keys('w', state)
        self.assertEqual(actions, [logic.ACTION_REFUSED])
        self.assertEqual(after, state)
        state, _ = type_keys('m', state)
        self.assertEqual(state.mode, MODE_MANUAL)
        self.assertEqual(logic.velocity(state, 0.0, SETTINGS), (0.0,) * 6)


class TestActions(unittest.TestCase):
    """All other keys."""

    def test_table(self):
        """Every key of the owner's table has its action."""
        for key, action in (('l', logic.ACTION_LIGHTS), ('n', logic.ACTION_CAPTURE),
                            ('c', logic.ACTION_RECORD), ('m', logic.ACTION_MODE),
                            ('v', logic.ACTION_VIEW), (ESCAPE_KEY, logic.ACTION_STOP)):
            self.assertEqual(logic.press(TeleopState(), key, 0.0, SETTINGS)[1], action)

    def test_unknown_keys_do_nothing(self):
        """Only the keys of the table have a meaning."""
        known = set('wsadqerf+-=_ lncmvWSADQERFLNCMV')
        for code in range(0x20, 0x7f):
            if chr(code) not in known:
                state, action = logic.press(TeleopState(), chr(code), 0.0, SETTINGS)
                self.assertEqual((state, action), (TeleopState(), logic.ACTION_NONE))

    def test_switches(self):
        """Lights start on, recording starts off, the views are a circle."""
        self.assertFalse(type_keys('l')[0].lights_on)
        self.assertTrue(type_keys('ll')[0].lights_on)
        self.assertTrue(type_keys('c')[0].recording)
        self.assertFalse(type_keys('cc')[0].recording)
        self.assertEqual(type_keys('v' * len(SETTINGS.observer_views))[0].view, 0)

    def test_emergency_stop(self):
        """Escape also leaves AUTO and forgets the pressed motion keys."""
        state, _ = type_keys('w')
        state, _ = logic.press(state, ESCAPE_KEY, 0.0, SETTINGS)
        self.assertEqual(logic.velocity(state, 0.0, SETTINGS), (0.0,) * 6)
        state, _ = logic.press(TeleopState(mode=MODE_AUTO), ESCAPE_KEY, 0.0, SETTINGS)
        self.assertEqual(state.mode, MODE_MANUAL)

    def test_help_lists_all_keys(self):
        """The printed help is complete."""
        for word in ('W / S', 'A / D', 'Q / E', 'R / F', '+  /  -', 'Space', 'Esc', ' L ', ' N ',
                     ' C ', ' M ', ' V '):
            self.assertIn(word, logic.HELP)


class TestSettings(unittest.TestCase):
    """Settings that cannot work are refused."""

    def test_wrong_settings(self):
        """Levels, start level, yaw rate, timeout and views are checked."""
        for changes in ({'speed_levels': ()}, {'speed_levels': (0.0, 1.0)}, {'start_level': 5},
                        {'speed_levels': (0.1, math.nan)}, {'start_level': -1},
                        {'yaw_rate_per_speed': -1.0}, {'yaw_rate_per_speed': math.nan},
                        {'key_timeout': 0.0}, {'key_timeout': math.inf}, {'observer_views': ()}):
            with self.subTest(changes), self.assertRaises(ValueError):
                TeleopSettings(**changes)


class TestStopConfirmation(unittest.TestCase):
    """The emergency stop from the key press to the release."""

    def test_normal_course(self):
        """Request, confirmation, release: the release is reported once."""
        stop = logic.StopConfirmation()
        self.assertFalse(stop.on_status(False))
        stop.request()
        self.assertFalse(stop.on_status(False))  # status sent before the request arrived
        self.assertTrue(stop.requested and not stop.confirmed)
        self.assertFalse(stop.on_status(True))
        self.assertTrue(stop.confirmed)
        self.assertTrue(stop.on_status(False))
        self.assertFalse(stop.on_status(False))
        self.assertFalse(stop.requested)


if __name__ == '__main__':
    unittest.main()
