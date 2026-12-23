"""Tests of the thruster allocation with the generated file config/thrusters.yaml."""

import copy
import math
from pathlib import Path
import unittest

from auv_control.thruster_allocation import AXES, ThrusterAllocation
import numpy as np
import yaml

CONFIG = Path(__file__).resolve().parents[1] / 'config' / 'thrusters.yaml'
SURGE, SWAY, HEAVE, ROLL, PITCH, YAW = range(6)


def unit(axis, size=1.0):
    """Return a wrench with one element."""
    wrench = [0.0] * 6
    wrench[axis] = size
    return wrench


class TestThrusterFile(unittest.TestCase):
    """The file must agree with itself and with the drawing of the vehicle."""

    @classmethod
    def setUpClass(cls):
        """Load the file once."""
        cls.data = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
        cls.allocation = ThrusterAllocation.from_description(cls.data)

    def test_order_and_names(self):
        """The command order is T1..T8."""
        self.assertEqual(self.allocation.names, tuple(f'T{i}' for i in range(1, 9)))

    def test_matrix_against_plain_cross_product(self):
        """Every column is [d, (p - cg) x d + reaction torque]."""
        model = self.data['thruster_model']
        arm = model['kq'] * model['propeller_diameter_m'] / model['kt_forward']
        center = self.data['center_of_gravity_m']
        for index, thruster in enumerate(self.data['thrusters']):
            x, y, z = (p - c for p, c in zip(thruster['position_m'], center))
            dx, dy, dz = thruster['direction']
            turn = {'right': -arm, 'left': arm}[thruster['handedness']]
            expected = [dx, dy, dz,
                        y * dz - z * dy + turn * dx,
                        z * dx - x * dz + turn * dy,
                        x * dy - y * dx + turn * dz]
            np.testing.assert_allclose(self.allocation.matrix[:, index], expected, atol=1e-6)

    def test_directions(self):
        """T1..T4 are horizontal at 45 deg, T5..T8 vertical with down as positive."""
        for thruster in self.allocation.thrusters[:4]:
            self.assertAlmostEqual(abs(thruster.direction[0]), math.sqrt(0.5), places=5)
            self.assertAlmostEqual(abs(thruster.direction[1]), math.sqrt(0.5), places=5)
        for thruster in self.allocation.thrusters[4:]:
            self.assertEqual(thruster.direction, (0.0, 0.0, 1.0))

    def test_edited_file_is_refused(self):
        """A position, matrix element or limit changed in one place only raises an error."""
        moved, matrix, limit, lost = (copy.deepcopy(self.data) for _ in range(4))
        moved['thrusters'][0]['position_m'][1] += 0.05
        matrix['allocation_matrix']['matrix'][5][2] *= -1.0
        limit['thruster_model']['max_force_forward_n'] = 20.0
        del lost['thrusters'][7]
        for data in (moved, matrix, limit, lost):
            with self.assertRaises(ValueError):
                ThrusterAllocation.from_description(data)


class TestAllocation(unittest.TestCase):
    """Behaviour of the allocation."""

    @classmethod
    def setUpClass(cls):
        """Load the file once."""
        cls.allocation = ThrusterAllocation.from_file(CONFIG)
        cls.random = np.random.default_rng(1)

    def test_small_wrench_is_exact(self):
        """Without saturation the forces produce exactly the wanted wrench."""
        for _ in range(200):
            wrench = self.random.uniform(-1.0, 1.0, 6) * [6.0, 6.0, 8.0, 1.0, 0.4, 2.0]
            result = self.allocation.solve(wrench)
            self.assertLess(result.saturation_ratio, 1.0)
            np.testing.assert_allclose(self.allocation.wrench_from_forces(result.forces), wrench,
                                       atol=1e-9)
            np.testing.assert_allclose(result.wrench, wrench, atol=1e-9)

    def test_minimum_norm(self):
        """No other force distribution with the same wrench has a smaller norm."""
        matrix = self.allocation.matrix
        projector = np.eye(8) - np.linalg.pinv(matrix) @ matrix
        for _ in range(100):
            wrench = self.random.uniform(-1.0, 1.0, 6)
            forces = self.allocation.allocate(wrench)
            other = forces + projector @ self.random.uniform(-1.0, 1.0, 8)
            np.testing.assert_allclose(matrix @ other, wrench, atol=1e-9)
            self.assertLessEqual(np.linalg.norm(forces), np.linalg.norm(other) + 1e-12)

    def test_saturation_keeps_the_direction(self):
        """A too large wrench is scaled as a whole and one thruster reaches its limit."""
        for _ in range(200):
            wrench = self.random.normal(size=6) * [60.0, 60.0, 80.0, 10.0, 5.0, 20.0]
            result = self.allocation.solve(wrench)
            np.testing.assert_allclose(result.wrench * max(1.0, result.saturation_ratio), wrench,
                                       rtol=1e-9, atol=1e-9)
            load = np.where(result.forces >= 0.0, result.forces / self.allocation.force_forward,
                            -result.forces / self.allocation.force_reverse)
            self.assertLessEqual(load.max(), 1.0 + 1e-12)
            if result.saturation_ratio > 1.0:
                self.assertAlmostEqual(load.max(), 1.0, places=9)
                self.assertAlmostEqual(np.abs(self.allocation.setpoints(wrench)).max(), 1.0)

    def test_signs(self):
        """Forward, right, down and a right turn use the expected thrusters."""
        surge = self.allocation.allocate(unit(SURGE, 5.0))
        self.assertTrue(np.all(surge[:4] > 0.0))
        sway = self.allocation.allocate(unit(SWAY, 5.0))
        self.assertEqual(np.sign(sway[:4]).tolist(), [1.0, -1.0, -1.0, 1.0])
        heave = self.allocation.allocate(unit(HEAVE, 5.0))
        self.assertTrue(np.all(heave[4:] > 0.0))
        yaw = self.allocation.allocate(unit(YAW, 2.0))
        self.assertEqual(np.sign(yaw[:4]).tolist(), [1.0, -1.0, 1.0, -1.0])
        roll = self.allocation.allocate(unit(ROLL, 1.0))  # right side down
        self.assertEqual(np.sign(roll[4:]).tolist(), [-1.0, 1.0, -1.0, 1.0])
        pitch = self.allocation.allocate(unit(PITCH, 0.5))  # nose up
        self.assertEqual(np.sign(pitch[4:]).tolist(), [-1.0, -1.0, 1.0, 1.0])

    def test_zero(self):
        """No wanted wrench gives no command."""
        self.assertEqual(self.allocation.setpoints([0.0] * 6).tolist(), [0.0] * 8)

    def test_largest_pure_wrench(self):
        """The result of max_wrench is the point where the first thruster saturates."""
        for axis in range(len(AXES)):
            for sign in (1.0, -1.0):
                size = self.allocation.max_wrench(axis, sign)
                self.assertGreater(size, 0.0)
                ratio = self.allocation.solve(unit(axis, sign * size)).saturation_ratio
                self.assertAlmostEqual(ratio, 1.0, places=9)

    def test_wrong_input(self):
        """NaN, infinity and a wrong number of elements are refused."""
        for wrench in ([math.nan] + [0.0] * 5, [math.inf] + [0.0] * 5, [0.0] * 5):
            with self.assertRaises(ValueError):
                self.allocation.allocate(wrench)

    def test_too_few_axes(self):
        """A vehicle without vertical thrusters is refused."""
        with self.assertRaises(ValueError):
            ThrusterAllocation(self.allocation.thrusters[:4], self.allocation.matrix[:, :4])


class TestThrustLaw(unittest.TestCase):
    """Conversion between force and setpoint."""

    @classmethod
    def setUpClass(cls):
        """Load the file once."""
        cls.data = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
        cls.allocation = ThrusterAllocation.from_description(cls.data)

    def test_formula(self):
        """The force equals kT rho n |n| D^4."""
        model = self.data['thruster_model']
        for u in (-1.0, -0.4, 0.05, 0.7, 1.0):
            n = u * model['max_speed_rps']
            coefficient = model['kt_forward'] if u > 0.0 else model['kt_reverse']
            force = (coefficient * self.data['water_density_kg_m3'] * n * abs(n)
                     * model['propeller_diameter_m'] ** 4)
            np.testing.assert_allclose(self.allocation.setpoint_to_force([u] * 8), [force] * 8,
                                       rtol=1e-4)

    def test_exact_inverse(self):
        """Force to setpoint undoes setpoint to force everywhere, also close to zero."""
        for u in np.concatenate([np.linspace(-1.0, 1.0, 401), [1e-6, -1e-6, 1e-3, -1e-3]]):
            forces = self.allocation.setpoint_to_force([u] * 8)
            np.testing.assert_allclose(self.allocation.force_to_setpoint(forces), [u] * 8,
                                       rtol=1e-12, atol=1e-15)

    def test_no_dead_zone(self):
        """The smallest force already gives a command, and more force always gives more."""
        values = [self.allocation.force_to_setpoint([f] * 8)[0]
                  for f in np.linspace(-8.0, 11.0, 2001)]
        self.assertTrue(np.all(np.diff(values) > 0.0))
        self.assertGreater(self.allocation.force_to_setpoint([1e-6] * 8)[0], 1e-5)

    def test_limits(self):
        """Forces beyond the limits give full command, not more."""
        self.assertEqual(self.allocation.force_to_setpoint([1e3] * 8).tolist(), [1.0] * 8)
        self.assertEqual(self.allocation.force_to_setpoint([-1e3] * 8).tolist(), [-1.0] * 8)
        np.testing.assert_allclose(self.allocation.setpoint_to_force([5.0] * 8),
                                   self.allocation.force_forward)


if __name__ == '__main__':
    unittest.main()
