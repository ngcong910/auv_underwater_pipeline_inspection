"""Docstring check, runs only where ament_pep257 is installed (ROS 2)."""

from pathlib import Path
import unittest

try:
    from ament_pep257.main import main
except ImportError:
    main = None


@unittest.skipIf(main is None, 'ament_pep257 is not installed')
class TestPep257(unittest.TestCase):
    """PEP 257 with the settings of ROS 2."""

    def test_pep257(self):
        """No docstring errors in the package."""
        self.assertEqual(main(argv=[str(Path(__file__).resolve().parents[1])]), 0)


if __name__ == '__main__':
    unittest.main()
