"""Physics of the generated robot file, recomputed from the XML and the meshes alone.

`Compound` below repeats what Stonefish 1.6 does with a compound body (Compound.cpp,
SolidEntity.cpp) without using the code of auvsim, so a mistake in the generator shows up here.
The same numbers were read back from the simulator with `auv_sim_tool dynamics --info`.
"""

import math
import sys
import unittest
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auvsim import paths  # noqa: E402
from auvsim.vehicle import Vehicle  # noqa: E402

GRAVITY = 9.81


def numbers(node, name):
    """Attribute with numbers separated by spaces."""
    return np.array([float(x) for x in node.get(name).split()])


def pose(node):
    """(rotation, translation) of an element with xyz and rpy: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    (cr, cp, cy), (sr, sp, sy) = np.cos(numbers(node, "rpy")), np.sin(numbers(node, "rpy"))
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return rz @ ry @ rx, numbers(node, "xyz")


def obj_triangles(path):
    """Corner positions of an OBJ file."""
    points, faces = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        words = line.split()
        if words and words[0] == "v":
            points.append([float(x) for x in words[1:4]])
        elif words and words[0] == "f":
            faces.append([int(w.split("/")[0]) - 1 for w in words[1:]])
    return np.array(points)[np.array(faces)]


def solid(triangles):
    """Volume, centroid and inertia per density of a closed triangle mesh."""
    a, b, c = (triangles[:, k] for k in range(3))
    six = np.einsum("ij,ij->i", a, np.cross(b, c))
    centre = ((a + b + c) / 4 * six[:, None]).sum(0) / six.sum()
    a, b, c = a - centre, b - centre, c - centre
    six = np.einsum("ij,ij->i", a, np.cross(b, c))
    p = sum(np.einsum("i,ij,ik->jk", six, q, q) for q in (a, b, c, a + b + c)) / 120
    return six.sum() / 6, centre, np.trace(p) * np.eye(3) - p


def shifted(mass, offset):
    """Parallel-axis term."""
    return mass * (offset @ offset * np.eye(3) - np.outer(offset, offset))


class Compound:
    """Mass properties and drag of the base link in a robot file."""

    def __init__(self, robot, data_root, water_density):
        self.rho = water_density
        self.mass = self.added = self.volume = 0.0
        self.cg, self.cb, bodies = np.zeros(3), np.zeros(3), []
        self.drag_parts = []
        base = robot.find("base_link")
        for part in list(base.findall("external_part")) + list(base.findall("internal_part")):
            external, physics = part.tag == "external_part", part.get("physics")
            turn, move = pose(part.find("compound_transform"))
            mass = float(part.find("mass").get("value"))
            water, water_inertia, triangles = 0.0, np.zeros((3, 3)), None
            if part.get("type") == "model":
                own_turn, own_move = pose(part.find("physical/origin"))
                file = Path(data_root) / part.find("physical/mesh").get("filename")
                triangles = obj_triangles(file) @ own_turn.T + own_move
                volume, centre, inertia = solid(triangles)
                inertia = inertia * mass / volume
            elif part.get("type") == "cylinder":
                r, h = (float(part.find("dimensions").get(k)) for k in ("radius", "height"))
                volume, centre = math.pi * r * r * h, np.zeros(3)
                inertia = np.diag([mass * (3 * r * r + h * h) / 12] * 2 + [mass * r * r / 2])
                r2 = r * r * (math.pi / 16) / math.sin(math.pi / 16)      # 32-sided mesh
                water = water_density * math.pi * r2 * (2 * h + 1) / 3    # mean of the three axes
                water_inertia = np.diag([math.pi * water_density * h * h * r2 ** 1.5 / 12] * 2
                                        + [0.0])
            else:
                size = numbers(part.find("dimensions"), "xyz")
                volume, centre = size.prod(), np.zeros(3)
                inertia = np.diag(mass / 12 * ((size ** 2).sum() - size ** 2))
            geometric_centre = turn @ centre + move
            if part.find("inertia") is not None:
                centre = numbers(part.find("cg"), "xyz")
                inertia = np.diag(numbers(part.find("inertia"), "xyz"))
            centre = turn @ centre + move
            self.mass += mass
            self.cg += mass * centre
            if part.get("buoyant") == "true":
                self.volume += volume
                self.cb += volume * geometric_centre
            if not (external and physics == "submerged"):
                water, water_inertia = 0.0, np.zeros((3, 3))
            self.added += water
            bodies.append((mass + water, centre, turn @ (inertia + water_inertia) @ turn.T))
            if external and triangles is not None:
                self._add_drag(part, triangles @ turn.T + move, turn)
        self.cg /= self.mass
        self.cb /= self.volume
        self.inertia = sum(i + shifted(m, c - self.cg) for m, c, i in bodies)

    def _add_drag(self, part, triangles, turn):
        cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        length = np.linalg.norm(cross, axis=1)
        node = part.find("hydrodynamics")
        self.drag_parts.append((cross / length[:, None], length / 2, triangles.mean(1), turn,
                                numbers(node, "quadratic_drag"), numbers(node, "viscous_drag")))

    def drag(self, velocity, rate):
        """Force and moment about the CG for a motion in still water, body axes."""
        def weighted(vector, coefficients, turn):
            size = np.linalg.norm(vector)
            return vector * (np.abs(turn.T @ vector) @ coefficients / size) if size > 0 else vector

        force, moment = np.zeros(3), np.zeros(3)
        for normal, area, centre, turn, quadratic, viscous in self.drag_parts:
            arm = centre - self.cg
            flow = -(np.asarray(velocity) + np.cross(rate, arm))
            through = np.einsum("ij,ij->i", flow, normal)
            form = flow * (np.linalg.norm(flow, axis=1) * np.clip(-through, 0, None)
                           * area)[:, None]
            skin = (flow - through[:, None] * normal) * area[:, None]
            for field, scale, table in ((form, 0.5 * self.rho, quadratic),
                                        (skin, self.rho, viscous)):
                force += scale * weighted(field.sum(0), table, turn)
                moment += scale * weighted(np.cross(arm, field).sum(0), table, turn)
        return force, moment


class VehiclePhysicsTest(unittest.TestCase):
    """Numbers of auv_white.scn against the targets in vehicle.yaml."""

    @classmethod
    def setUpClass(cls):
        cls.vehicle = Vehicle.load()
        root = ElementTree.parse(cls.vehicle.folder / "auv_white.scn").getroot()
        cls.robot = root.find("robot")
        cls.body = Compound(cls.robot, paths.simulation_root(), cls.vehicle.density)

    def test_mass_and_buoyancy(self):
        body, targets = self.body, self.vehicle.data["hydrostatics"]
        self.assertAlmostEqual(body.volume, targets["displaced_volume_m3"], delta=1e-7)
        net = (body.rho * body.volume - body.mass) * GRAVITY
        self.assertAlmostEqual(net, targets["net_buoyancy_n"], delta=0.002)
        np.testing.assert_allclose(body.cg, targets["center_of_gravity_m"], atol=1e-6)
        np.testing.assert_allclose(body.cb, targets["center_of_buoyancy_m"], atol=1e-6)

    def test_added_mass(self):
        target = self.vehicle.data["added_mass"]["mass_kg"]
        self.assertAlmostEqual(self.body.added, target, delta=1e-3)

    def test_inertia(self):
        inertia = self.body.inertia
        np.testing.assert_allclose(np.diag(inertia), self.vehicle.total_inertia(), rtol=1e-4)
        self.assertLess(np.abs(inertia - np.diag(np.diag(inertia))).max(), 1e-3)
        # Stonefish sorts the principal axes by size; this order keeps them on the body axes
        self.assertLess(inertia[0, 0] + 0.05, inertia[1, 1])
        self.assertLess(inertia[1, 1] + 0.05, inertia[2, 2])
        # triangle inequality of a real body holds even without the added water
        rigid = np.diag(self.vehicle.rigid_inertia())
        self.assertGreater(rigid[0] + rigid[1], rigid[2])

    def test_drag_targets(self):
        targets = self.vehicle.data["drag"]
        for axis in range(3):
            speed = targets["reference_speed_m_s"][axis]
            for sign in (1.0, -1.0):
                velocity = np.zeros(3)
                velocity[axis] = sign * speed
                force = self.body.drag(velocity, np.zeros(3))[0]
                area = -sign * force[axis] / (0.5 * self.body.rho * speed ** 2)
                self.assertAlmostEqual(area, targets["cd_area_m2"][axis], delta=2e-5)
                sideways = np.delete(force, axis)
                self.assertLess(np.abs(sideways).max(), 0.01 * abs(force[axis]))
            # the slope at the reference speed is the slope of a square law
            above, below = np.zeros(3), np.zeros(3)
            above[axis], below[axis] = 1.01 * speed, 0.99 * speed
            slope = (self.body.drag(above, np.zeros(3))[0][axis]
                     - self.body.drag(below, np.zeros(3))[0][axis]) / (0.02 * speed)
            wanted = -self.body.rho * targets["cd_area_m2"][axis] * speed
            self.assertAlmostEqual(slope / wanted, 1.0, delta=0.002)

    def test_rotation_is_damped(self):
        for axis in range(3):
            for value in (0.2, 1.0, -1.0):
                rate = np.zeros(3)
                rate[axis] = value
                moment = self.body.drag(np.zeros(3), rate)[1]
                self.assertLess(moment[axis] * value, 0.0)
                # between a thin streamlined body and a flat plate of the same size
                if abs(value) == 1.0:
                    self.assertGreater(abs(moment[axis]), 0.3)
                    self.assertLess(abs(moment[axis]), 4.0)

    def test_roll_and_pitch_are_stable(self):
        lift = self.body.rho * self.body.volume * GRAVITY
        for axis in (0, 1):
            angle = math.radians(30.0)
            c, s = math.cos(angle), math.sin(angle)
            turn = (np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) if axis == 0
                    else np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]))
            up = turn.T @ np.array([0.0, 0.0, -1.0])
            moment = np.cross(self.body.cb - self.body.cg, lift * up)
            self.assertLess(moment[axis], -1.0)          # N m, back towards level
        level = np.cross(self.body.cb - self.body.cg, [0.0, 0.0, -lift])
        np.testing.assert_allclose(level, 0.0, atol=1e-3)

    def test_only_one_part_per_property(self):
        parts = {p.get("name"): p for p in self.robot.find("base_link")
                 if p.tag in ("external_part", "internal_part")}
        submerged = [n for n, p in parts.items()
                     if p.tag == "external_part" and p.get("physics") == "submerged"]
        self.assertEqual(submerged, ["AddedMass"])
        self.assertEqual([n for n, p in parts.items() if p.get("buoyant") == "true"],
                         ["Displacement"])
        self.assertEqual(len(parts), 1 + 8 + 2 + 3)
        for name, part in parts.items():
            if part.tag == "external_part":
                drag = part.find("hydrodynamics")
                self.assertEqual(len(numbers(drag, "quadratic_drag")), 3, name)
                self.assertEqual(len(numbers(drag, "viscous_drag")), 3, name)

    def test_added_mass_cylinder_is_inside_the_hull(self):
        part = next(p for p in self.robot.iter("external_part") if p.get("name") == "AddedMass")
        r, h = (float(part.find("dimensions").get(k)) for k in ("radius", "height"))
        centre = pose(part.find("compound_transform"))[1]
        triangles = obj_triangles(self.vehicle.folder / "meshes" / "hull_physics.obj")
        normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        for angle in np.linspace(0, 2 * math.pi, 48, endpoint=False):
            for z in (-h / 2, h / 2):
                point = centre + [r * math.cos(angle), r * math.sin(angle), z]
                outside = np.einsum("ij,ij->i", point - triangles[:, 0], normal)
                self.assertLess(outside.max(), 0.0)


if __name__ == "__main__":
    unittest.main()
