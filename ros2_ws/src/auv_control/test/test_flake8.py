"""Style check, runs only where ament_flake8 is installed (ROS 2)."""

from pathlib import Path
import unittest

try:
    from ament_flake8.main import main_with_errors
except ImportError:
    main_with_errors = None


@unittest.skipIf(main_with_errors is None, 'ament_flake8 is not installed')
class TestFlake8(unittest.TestCase):
    """PEP 8 with the settings of ROS 2."""

    def test_flake8(self):
        """No style errors in the package."""
        code, errors = main_with_errors(argv=[str(Path(__file__).resolve().parents[1])])
        self.assertEqual(code, 0, f'{len(errors)} style errors:\n' + '\n'.join(errors))


if __name__ == '__main__':
    unittest.main()
