"""Tests of the parameter conversion and of the guard around the student modules."""

import array
from dataclasses import dataclass
import math
import unittest

from auv_navigation.node_support import coerce_value, has_open_task, Level, ModuleGuard, require


class TestCoerceValue(unittest.TestCase):
    """Values from the YAML file get the type of the default value."""

    def test_accepted(self):
        for value, default, expected in (
                (20, 1.0, 20.0), (0.5, 1.0, 0.5), (3, 1, 3), (3.0, 1, 3), (True, False, True),
                ('a', '', 'a'), ([1, 2.5, 3], (0.0, 0.0, 0.0), (1.0, 2.5, 3.0)),
                (array.array('d', [1.0, 2.0]), (0.0, 0.0), (1.0, 2.0)),
                (['a', 'b'], ('', ''), ('a', 'b'))):
            with self.subTest(value=value):
                result = coerce_value('p', value, default)
                self.assertEqual(result, expected)
                self.assertIs(type(result), type(expected))

    def test_refused(self):
        for value, default in (
                ('20', 1.0), (True, 1.0), (math.nan, 1.0), (math.inf, 1.0), (None, 1.0),
                (0.5, 1), (True, 1), (1, False), ('true', False), (0.3, 'text'),
                ([1.0, 2.0], (0.0, 0.0, 0.0)), (1.0, (0.0, 0.0)), ('ab', ('', ''))):
            with self.subTest(value=value, default=default):
                with self.assertRaises(ValueError) as caught:
                    coerce_value('group.name', value, default)
                self.assertIn('group.name', str(caught.exception))

    def test_require(self):
        require(True, 'not raised')
        with self.assertRaisesRegex(ValueError, 'must be positive'):
            require(False, 'must be positive')


class Student:
    """Module in different states of completion."""

    def missing(self):
        """Raise like a skeleton."""
        raise NotImplementedError('TODO(student): Student.missing')

    def broken(self):
        """Fail with a bug."""
        return 1 / 0

    def answer(self, value):
        """Work."""
        return value


@dataclass
class Checked:
    """Result with a check method."""

    number: float

    def check(self):
        """Refuse NaN."""
        if math.isnan(self.number):
            raise ValueError('number is NaN')


class TestModuleGuard(unittest.TestCase):
    """A missing or broken module never stops the node."""

    def setUp(self):
        self.warnings, self.errors, self.time = [], [], 0.0
        self.guard = ModuleGuard(self.warnings.append, self.errors.append, lambda: self.time)
        self.student = Student()
        self.guard.register('module', True, self.student.missing, self.student.answer)

    def entry(self, name='module'):
        return next(entry for entry in self.guard.entries('m/') if entry.name == 'm/' + name)

    def test_result_is_passed_through(self):
        self.assertEqual(self.guard.call('module', self.student.answer, 7), 7)
        self.assertTrue(self.guard.run('module', self.student.answer, None))
        self.assertEqual(self.warnings + self.errors, [])

    def test_missing_module_is_reported_once(self):
        self.assertTrue(self.guard.is_available('module'), 'not known before the first call')
        for _ in range(100):
            self.assertIsNone(self.guard.call('module', self.student.missing))
        self.assertFalse(self.guard.run('module', self.student.missing))
        self.assertEqual(len(self.warnings), 1)
        self.assertIn('module "module" is not available', self.warnings[0])
        self.assertIn('Student.missing', self.warnings[0])
        self.assertEqual(self.errors, [])
        self.assertFalse(self.guard.is_available('module'))
        self.assertEqual((self.entry().level, self.entry().message),
                         (Level.WARN, 'not implemented'))

    def test_open_tasks_are_shown_before_the_first_call(self):
        self.assertTrue(has_open_task(self.student.missing))
        self.assertFalse(has_open_task(self.student.answer))
        self.assertEqual(self.guard.unfinished(), ['module'])
        self.assertEqual(self.entry().level, Level.WARN)
        self.assertEqual(self.entry().values['missing'], 'missing')
        self.guard.register('finished', True, self.student.answer)
        self.assertEqual(self.entry('finished').message, 'not used yet')

    def test_partly_written_module_is_still_used(self):
        self.guard.call('module', self.student.missing)
        self.guard.call('module', self.student.answer, 1)
        self.assertTrue(self.guard.is_available('module'))
        self.assertEqual(self.entry().message, 'only partly implemented')

    def test_bug_is_reported_with_traceback_but_not_every_time(self):
        for step in range(250):
            self.time = 0.1 * step
            self.assertIsNone(self.guard.call('module', self.student.broken))
        self.assertEqual(len(self.errors), 3, 'at 0, 10 and 20 s')
        self.assertIn('ZeroDivisionError', self.errors[0])
        self.assertIn('Traceback', self.errors[0])
        self.assertEqual(self.entry().level, Level.ERROR)

    def test_module_that_works_again(self):
        numbers = iter([None, 5])

        def sometimes():
            return 10 / next(numbers)

        self.assertIsNone(self.guard.call('module', sometimes))
        self.assertEqual(self.entry().level, Level.ERROR)
        self.assertEqual(self.guard.call('module', sometimes), 2.0)
        self.assertEqual((self.entry().level, self.entry().message), (Level.OK, 'running'))

    def test_wrong_result_counts_as_failure(self):
        call = self.guard.call
        self.assertIsNone(call('module', self.student.answer, 'text', expect=Checked))
        self.assertIn('answer returned str, expected Checked', self.errors[0])
        self.assertIsNone(call('module', self.student.answer, Checked(math.nan), expect=Checked))
        self.assertIn('number is NaN', self.entry().message)
        good = Checked(1.0)
        self.assertIs(call('module', self.student.answer, good, expect=Checked), good)
        self.assertIsNone(call('module', self.student.answer, None, expect=Checked))
        self.assertEqual(self.entry().level, Level.OK, 'None is an allowed answer')

    def test_module_that_is_switched_off_is_never_called(self):
        self.guard.register('off', False, self.student.missing)
        self.assertFalse(self.guard.run('off', self.fail))
        self.assertFalse(self.guard.is_available('off'))
        self.assertEqual((self.entry('off').level, self.entry('off').message),
                         (Level.OK, 'switched off by parameter'))

    def test_ctrl_c_is_not_swallowed(self):
        def interrupt():
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.guard.call('module', interrupt)


if __name__ == '__main__':
    unittest.main()
