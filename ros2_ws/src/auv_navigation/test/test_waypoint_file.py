"""Tests of loading and checking a route file."""

import math
from pathlib import Path
import tempfile
import unittest

from auv_navigation.waypoint_navigation import (
    load_waypoints, parse_waypoints, WaypointFileError, WaypointParameters)

EXAMPLE = Path(__file__).resolve().parents[1] / 'config' / 'waypoints_example.csv'
PARAMETERS = WaypointParameters()


class TestGoodFiles(unittest.TestCase):
    """Files that must be accepted."""

    def test_example_of_the_package(self):
        route = load_waypoints(EXAMPLE, PARAMETERS)
        self.assertEqual(len(route), 4)
        self.assertEqual((route[0].x, route[0].y, route[0].z), (0.0, 0.0, 3.0))
        self.assertAlmostEqual(route[0].speed, 0.2)
        self.assertAlmostEqual(route[0].hold, 5.0)
        self.assertAlmostEqual(route[2].heading, math.pi / 2)
        self.assertAlmostEqual(route[2].radius, 1.0)
        self.assertAlmostEqual(route[3].heading, math.pi)

    def test_empty_cells_and_missing_columns_use_the_defaults(self):
        route = parse_waypoints(['x,y,z,heading_deg', '1,2,3,'], PARAMETERS)
        self.assertIsNone(route[0].heading)
        self.assertEqual((route[0].speed, route[0].radius, route[0].hold), (
            PARAMETERS.speed, PARAMETERS.radius, 0.0))

    def test_comments_spaces_and_column_order(self):
        route = parse_waypoints(
            ['# survey A', '', ' z , x,y', '# first', '3.5, 1, 2 ', '3.5,2,2'], PARAMETERS)
        self.assertEqual([(point.x, point.y, point.z) for point in route],
                         [(1.0, 2.0, 3.5), (2.0, 2.0, 3.5)])

    def test_file_saved_by_a_spreadsheet_program(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'route.csv'
            path.write_bytes('\ufeffx,y,z\r\n1,2,3\r\n4,5,6\r\n'.encode('utf-8'))
            self.assertEqual(len(load_waypoints(path, PARAMETERS)), 2)


class TestBadFiles(unittest.TestCase):
    """Files that must be refused with a useful text."""

    def assert_problem(self, lines, *texts):
        with self.assertRaises(WaypointFileError) as caught:
            parse_waypoints(lines, PARAMETERS, 'route.csv')
        message = str(caught.exception)
        self.assertIn('route.csv', message)
        for text in texts:
            self.assertIn(text, message)

    def test_header(self):
        self.assert_problem([], 'empty')
        self.assert_problem(['# only a comment'], 'empty')
        self.assert_problem(['x,y', '1,2'], 'column "z" is missing')
        self.assert_problem(['x,y,z,heading', '1,2,3,4'], 'unknown column "heading"')
        self.assert_problem(['x,y,z,x', '1,2,3,4'], 'appears twice')
        self.assert_problem(['x;y;z', '1;2;3'], 'comma')

    def test_no_waypoint(self):
        self.assert_problem(['x,y,z'], 'no waypoint')

    def test_all_mistakes_are_listed_with_their_line(self):
        self.assert_problem(
            ['# comment', 'x,y,z,speed_mps', '1,2,abc,', '1,2,-3,', '1,2', '4,4,4,9', '5,5,5,nan'],
            'line 3: z = "abc"', 'line 4: z = -3 is above the water surface',
            'line 5: 2 values, expected 4', 'line 6: speed_mps = 9', 'line 7: speed_mps = "nan"')

    def test_limits(self):
        self.assert_problem(['x,y,z', '0,0,40.1'], 'deeper than the limit')
        self.assert_problem(['x,y,z,speed_mps', '0,0,1,0'], 'speed_mps')
        self.assert_problem(['x,y,z,radius_m', '0,0,1,0'], 'radius_m')
        self.assert_problem(['x,y,z,hold_s', '0,0,1,-1'], 'hold_s')
        self.assert_problem(['x,y,z,heading_deg', '0,0,1,400'], 'heading_deg')

    def test_same_place_twice(self):
        self.assert_problem(['x,y,z', '1,2,3', '1,2,3.01'], 'line 3', 'same place')

    def test_required_cell_must_not_be_empty(self):
        self.assert_problem(['x,y,z', '1,,3'], 'line 2: y = ""')

    def test_missing_file(self):
        with self.assertRaises(WaypointFileError) as caught:
            load_waypoints('/does/not/exist.csv', PARAMETERS)
        self.assertIn('cannot be read', str(caught.exception))

    def test_long_list_of_mistakes_is_shortened(self):
        lines = ['x,y,z'] + ['a,b,c'] * 100
        with self.assertRaises(WaypointFileError) as caught:
            parse_waypoints(lines, PARAMETERS)
        self.assertEqual(len(caught.exception.problems), 300)
        self.assertIn('280 more', str(caught.exception))


if __name__ == '__main__':
    unittest.main()
