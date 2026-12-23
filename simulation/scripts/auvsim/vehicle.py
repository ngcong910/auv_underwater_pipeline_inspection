"""Vehicle model: reads vehicle.yaml and derives what the simulator and ROS 2 need.

vehicle.yaml plus the generated file meshes/hull_physics.obj are the only inputs.  From them come
mass, inertia, drag coefficients, the thruster model, the allocation matrix, the robot element of
the scenarios and the mounts of camera, sonar and lamps.

How Stonefish 1.6 treats a compound body (read in Compound.cpp and SolidEntity.cpp):
* mass, centre of gravity and inertia are summed over all parts;
* displaced volume and centre of buoyancy come from the parts with buoyant="true";
* added mass comes only from external parts with physics="submerged", as one scalar for all axes;
* drag comes from the triangles of every external part, with coefficients per part:
    F = 0.5*rho*Cq*sum(A*max(-n.v,0))*|v|*v   (attribute quadratic_drag, really cubic in v)
      + rho*Cv*sum(A*v_tangential)            (attribute viscous_drag, linear in v).
Therefore the base link is built from separate parts, each of which carries one property.
"""

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import geometry, paths, scn

GRAVITY = 9.81                 # constant of the simulator [m/s^2]
SOURCES = ("drawn_shell", "assumption", "library_limit", "measured")
DEFAULT_VEHICLE = "vehicles/auv_white"
PART_MASS = 0.001              # mass of the helper parts [kg]; the total is compensated exactly
CYLINDER_AREA_FACTOR = (2.0 * math.pi / 32.0) / math.sin(2.0 * math.pi / 32.0)  # 32-sided mesh
HULL_LOOK = "auv_shell"
HELPER_LOOK = "auv_helper"
MATERIAL = "Neutral"

TOPICS = {
    "imu": "/auv/sensors/imu",
    "pressure": "/auv/sensors/pressure",
    "dvl": "/auv/sensors/dvl",
    "altitude": "/auv/sensors/altitude",
    "camera": "/auv/sensors/camera",
    "fls": "/auv/sensors/fls",
    "odometry": "/auv/ground_truth/odometry",
    "segmentation": "/auv/ground_truth/segmentation",
    "depth": "/auv/ground_truth/depth",
    "setpoints": "/auv/thrusters/setpoints",
    "thruster_state": "/auv/thrusters/state",
    "light_left": "/auv/lights/left",
    "light_right": "/auv/lights/right",
}


# --------------------------------------------------------------------------- reading the file
def unwrap(node, trail="vehicle"):
    """Replace every {value, source, reason} entry by its value and check the source."""
    if isinstance(node, dict):
        if "value" in node:
            if node.get("source") not in SOURCES:
                raise ValueError(f"{trail}: source must be one of {', '.join(SOURCES)}")
            if node["source"] != "drawn_shell" and not node.get("reason"):
                raise ValueError(f"{trail}: a value with source {node['source']} needs a reason")
            return node["value"]
        return {key: unwrap(child, f"{trail}.{key}") for key, child in node.items()}
    if isinstance(node, list):
        return [unwrap(child, f"{trail}[{i}]") for i, child in enumerate(node)]
    if isinstance(node, (int, float)) and not isinstance(node, bool) \
            and not trail.endswith("format_version"):
        raise ValueError(f"{trail}: the number {node} has no source")
    return node


# --------------------------------------------------------------------------- thrusters
@dataclass(frozen=True)
class Thruster:
    """One ducted propeller.  A positive command pushes the vehicle along `direction`."""

    name: str
    label: str
    position: np.ndarray        # duct centre in the body frame [m]
    direction: np.ndarray       # unit vector in the body frame
    right_handed: bool

    @property
    def rpy(self):
        """Orientation of the actuator frame: its +X axis is the thrust direction [rad]."""
        return geometry.rpy_for_x_axis(self.direction)

    @property
    def reaction_sign(self):
        """Sign of the reaction torque about `direction` for positive thrust."""
        return -1.0 if self.right_handed else 1.0


@dataclass(frozen=True)
class ThrusterModel:
    """Steady thrust and torque: F = kT*rho*n^2*D^4, Q = kQ*rho*n^2*D^5, n = u*n_max [rev/s]."""

    diameter: float
    max_speed: float            # [rev/s] at command +-1
    density: float
    kt_forward: float
    kt_reverse: float
    kq: float
    time_constant: float
    watchdog: float

    def force(self, command):
        """Static force along the thruster direction [N] for a command in [-1, 1]."""
        u = float(np.clip(command, -1.0, 1.0))
        kt = self.kt_forward if u >= 0.0 else self.kt_reverse
        return kt * self.density * u * abs(u) * self.max_speed ** 2 * self.diameter ** 4

    def torque(self, command):
        """Magnitude of the propeller torque [N m] for a command in [-1, 1]."""
        u = float(np.clip(command, -1.0, 1.0))
        return self.kq * self.density * u * u * self.max_speed ** 2 * self.diameter ** 5

    @property
    def max_forward(self):
        """Largest static force along the direction [N]."""
        return self.force(1.0)

    @property
    def max_reverse(self):
        """Largest static force against the direction [N], positive number."""
        return -self.force(-1.0)

    @property
    def torque_per_force(self):
        """Reaction torque per newton of forward thrust [m]."""
        return self.kq * self.diameter / self.kt_forward


# --------------------------------------------------------------------------- compound parts
@dataclass
class Part:
    """One part of the compound base link, in the words of the scenario file."""

    name: str
    kind: str                   # model, cylinder or box
    external: bool
    physics: str                # floating (drag, no added mass) or submerged
    buoyant: bool
    position: np.ndarray        # part frame in the body frame, axes parallel to the body axes
    mass: float
    note: str = ""
    mesh_file: str = ""
    visual_file: str = ""
    mesh_rpy: tuple = (0.0, 0.0, 0.0)
    dimensions: dict = field(default_factory=dict)
    inertia: np.ndarray = None  # principal moments; None = scaled from the geometry
    cg: np.ndarray = None       # in the part frame; None = centroid
    quadratic: np.ndarray = field(default_factory=lambda: np.zeros(3))
    viscous: np.ndarray = field(default_factory=lambda: np.zeros(3))


def front_area(mesh):
    """Area of the faces that meet the flow for motion along x, y, z, projected on that axis."""
    normal, area = geometry.face_normals_areas(mesh)
    return (np.clip(normal, 0.0, None) * area[:, None]).sum(0)


def skin_area(mesh):
    """3x3 matrix sum(A*(1 - n n^T)); column i is the friction vector of unit speed along i."""
    normal, area = geometry.face_normals_areas(mesh)
    return area.sum() * np.eye(3) - (normal * area[:, None]).T @ normal


def straight_drag(mesh, quadratic, viscous):
    """Drag of one part in straight motion along x, y or z as Stonefish computes it.

    Returns (a, b) with F/rho = a*v^3 + b*v.  The library weights the three viscous coefficients
    with the direction of the friction force, which is not exactly the direction of motion.
    """
    skin = skin_area(mesh)
    weights = np.abs(skin) / np.linalg.norm(skin, axis=0)
    return 0.5 * np.asarray(quadratic) * front_area(mesh), \
        np.asarray(viscous) @ weights * np.diag(skin)


def cylinder_added_mass(radius, height, density):
    """Mean added mass [kg] and transverse added inertia [kg m^2] of a cylinder primitive."""
    r2 = CYLINDER_AREA_FACTOR * radius ** 2
    return (density * math.pi * r2 * (2.0 * height + 1.0) / 3.0,
            math.pi * density * height ** 2 * r2 ** 1.5 / 12.0)


class Vehicle:
    """Everything derived from one vehicle folder."""

    def __init__(self, data, folder=None):
        """`data` is the parsed vehicle.yaml, `folder` the directory that holds meshes/."""
        self.raw = data
        self.data = unwrap(data)
        self.folder = Path(folder) if folder else paths.data_path(DEFAULT_VEHICLE)
        self._hull = None

    @classmethod
    def load(cls, folder=None):
        """Read `<folder>/vehicle.yaml` (default: simulation/vehicles/auv_white)."""
        folder = Path(folder) if folder else paths.data_path(DEFAULT_VEHICLE)
        return cls(paths.read_yaml(folder / "vehicle.yaml"), folder)

    # ------------------------------------------------------------ names and files
    @property
    def name(self):
        """Name of the vehicle folder."""
        return self.data["name"]

    @property
    def robot_name(self):
        """Name of the robot in the scenario."""
        return self.data["robot_name"]

    @property
    def base_link(self):
        """Name of the base link."""
        return self.data["base_link"]

    def file(self, relative):
        """Name of a vehicle file relative to the simulator data directory."""
        return f"vehicles/{self.name}/{relative}"

    @property
    def hull(self):
        """Closed convex hull mesh of the fairing (generated)."""
        if self._hull is None:
            path = self.folder / "meshes" / "hull_physics.obj"
            if not path.is_file():
                raise FileNotFoundError(
                    f"{path} is missing, run: python simulation/scripts/generate_vehicle.py")
            self._hull = geometry.read_obj(path)
        return self._hull

    @hull.setter
    def hull(self, mesh):
        self._hull = mesh

    # ------------------------------------------------------------ mass and buoyancy
    @property
    def density(self):
        """Water density [kg/m^3] the vehicle is trimmed for."""
        return float(self.data["hydrostatics"]["water_density_kg_m3"])

    @property
    def volume(self):
        """Displaced volume [m^3]."""
        return float(self.data["hydrostatics"]["displaced_volume_m3"])

    @property
    def mass(self):
        """Mass including the water in the flooded fairing [kg]."""
        return self.density * self.volume - self.data["hydrostatics"]["net_buoyancy_n"] / GRAVITY

    @property
    def cg(self):
        """Centre of gravity in the body frame [m]."""
        return np.array(self.data["hydrostatics"]["center_of_gravity_m"], dtype=float)

    @property
    def cb(self):
        """Centre of buoyancy in the body frame [m]."""
        return np.array(self.data["hydrostatics"]["center_of_buoyancy_m"], dtype=float)

    @property
    def added_mass(self):
        """Added mass, the same for all axes [kg]."""
        return float(self.data["added_mass"]["mass_kg"])

    def rigid_inertia(self):
        """Inertia tensor about the centre of gravity without added inertia [kg m^2]."""
        unit_mass = float(self.data["inertia"]["thruster_mass_kg"])
        volume, centroid, per_density = geometry.solid_properties(self.hull)
        hull_mass = self.mass - unit_mass * len(self.thrusters)
        tensor = per_density * hull_mass / volume
        tensor = tensor + geometry.point_inertia(hull_mass, centroid - self.cg)
        for thruster in self.thrusters:
            tensor = tensor + geometry.point_inertia(unit_mass, thruster.position - self.cg)
        return tensor

    def total_inertia(self):
        """Moments about the body axes that the simulator uses, with added inertia [kg m^2]."""
        added = np.array(self.data["inertia"]["added_rotational_kg_m2"], dtype=float)
        return np.diag(self.rigid_inertia()) + added

    # ------------------------------------------------------------ thrusters
    @property
    def thrusters(self):
        """List of the eight thrusters in the order T1 to T8."""
        out = []
        for unit in self.data["thrusters"]["units"]:
            out.append(Thruster(unit["name"], unit["label"],
                                np.array(unit["position_m"], dtype=float),
                                geometry.unit(unit["direction"]),
                                {"right": True, "left": False}[unit["handedness"]]))
        return out

    @property
    def thruster_model(self):
        """Common thrust model of all thrusters."""
        data = self.data["thrusters"]
        diameter = float(data["propeller_diameter_m"])
        speed = float(data["max_speed_rpm"]) / 60.0
        forward = data["static_thrust_forward_n"] / (self.density * speed ** 2 * diameter ** 4)
        return ThrusterModel(diameter, speed, self.density, forward,
                             forward * data["reverse_to_forward_ratio"],
                             float(data["torque_coefficient"]), float(data["time_constant_s"]),
                             float(data["watchdog_timeout_s"]))

    def allocation_matrix(self):
        """6x8 matrix B: thruster forces [N] -> force and moment about the CG, body FRD.

        The moment rows contain lever arm x force plus the reaction torque of the propeller,
        linearised with the forward coefficients: Q = s * (kQ*D/kT_forward) * F about the thrust
        direction, s = -1 for a right-handed and +1 for a left-handed propeller.  In reverse the
        real reaction torque is larger by kT_forward/kT_reverse.
        """
        matrix = np.zeros((6, len(self.thrusters)))
        arm = self.thruster_model.torque_per_force
        for i, thruster in enumerate(self.thrusters):
            d = thruster.direction
            matrix[:3, i] = d
            matrix[3:, i] = np.cross(thruster.position - self.cg, d) \
                + thruster.reaction_sign * arm * d
        return matrix

    # ------------------------------------------------------------ drag
    def helper_mesh(self, kind):
        """Closed cylinder along +X that stands for a duct or a lamp in the physics."""
        if kind == "duct":
            data = self.data["thrusters"]
            return geometry.cylinder_mesh(data["duct_outer_diameter_m"] / 2.0,
                                          data["duct_length_m"], 16)
        data = self.data["lamps"]
        return geometry.cylinder_mesh(data["housing_radius_m"], data["housing_length_m"], 16)

    def _bluff_coefficients(self, mesh, drag_coefficient):
        """Equal coefficients for all axes, which keeps force and torque of a part consistent."""
        speed = float(self.data["drag"]["reference_speed_m_s"][0])
        front = front_area(mesh)
        _, friction = straight_drag(mesh, np.zeros(3), np.ones(3))
        return (np.full(3, drag_coefficient / (2.0 * speed)),
                np.full(3, drag_coefficient * speed / 4.0 * float(np.mean(front / friction))))

    def drag_law(self):
        """Wanted drag per axis as (a, b) with F/rho = a*v^3 + b*v [m^2 s/m, m^2 m/s]."""
        area = np.array(self.data["drag"]["cd_area_m2"], dtype=float)
        speed = np.array(self.data["drag"]["reference_speed_m_s"], dtype=float)
        return area / (4.0 * speed), area * speed / 4.0

    def drag_force(self, axis, speed):
        """Drag [N] of straight motion along body axis 0, 1 or 2 at `speed` [m/s]."""
        cubic, linear = self.drag_law()
        return self.density * (cubic[axis] * speed ** 3 + linear[axis] * speed)

    # ------------------------------------------------------------ mounts
    def lamp_mounts(self, mount=None):
        """{'left': (position, axis), 'right': ...}: spot lamps aimed at the camera axis."""
        lamps, camera = self.data["lamps"], self.data["sensors"]["camera"]
        mount = mount or lamps["default_mount"]
        if mount not in lamps["mounts"]:
            raise ValueError(f"unknown lamp mount '{mount}', use {', '.join(lamps['mounts'])}")
        tilt = math.radians(camera["tilt_down_deg"])
        target = np.array(camera["position_m"]) + float(lamps["aim_distance_m"]) \
            * np.array([math.cos(tilt), 0.0, math.sin(tilt)])
        out = {}
        for side in ("left", "right"):
            position = np.array(lamps["mounts"][mount][f"{side}_m"], dtype=float)
            out[side] = (position, geometry.unit(target - position))
        return out

    def sensor_mounts(self):
        """{name: (position [m], rpy [rad])} of every sensor frame in the body frame.

        Camera and fls use the optical convention (z along the view axis).  The DVL is mounted
        with rpy = 0 and beams along +z, so its axes are the body axes.
        """
        sensors = self.data["sensors"]
        out = {}
        for name in ("imu", "pressure", "dvl", "odometry"):
            out[name] = (tuple(float(x) for x in sensors[name]["position_m"]), (0.0, 0.0, 0.0))
        for name in ("camera", "fls"):
            out[name] = (tuple(float(x) for x in sensors[name]["position_m"]),
                         geometry.optical_rpy(math.radians(sensors[name]["tilt_down_deg"])))
        out["segmentation"] = out["depth"] = out["camera"]
        return out

    # ------------------------------------------------------------ compound body
    def compound_parts(self):
        """Parts of the base link.  Their sum has exactly the wanted mass, CG and inertia."""
        zero = np.zeros(3)
        lamps = self.lamp_mounts("boom")
        data = self.data
        parts = [Part("Hull", "model", True, "floating", False, zero, PART_MASS,
                      "shape for drag, collision and display",
                      self.file("meshes/hull_physics.obj"), self.file("meshes/auv_visual.obj"))]
        duct = self.helper_mesh("duct")
        lamp = self.helper_mesh("lamp")
        helpers = []
        for thruster in self.thrusters:
            helpers.append((f"Duct{thruster.name}", thruster.position, thruster.rpy, duct,
                            "meshes/duct_physics.obj", data["drag"]["duct_cd"],
                            f"duct of {thruster.name}, {thruster.label}"))
        for side, (position, axis) in lamps.items():
            helpers.append((f"Lamp{side.capitalize()}", self._lamp_centre(position, axis),
                            geometry.rpy_for_x_axis(axis), lamp, "meshes/lamp_physics.obj",
                            data["drag"]["lamp_cd"], f"{side} lamp housing on its boom"))
        cubic, linear = self.drag_law()
        for name, position, rpy, mesh, file, coefficient, note in helpers:
            turned = mesh.transformed(geometry.rpy_to_matrix(*rpy))
            quadratic, viscous = self._bluff_coefficients(turned, coefficient)
            part_cubic, part_linear = straight_drag(turned, quadratic, viscous)
            cubic, linear = cubic - part_cubic, linear - part_linear
            parts.append(Part(name, "model", True, "floating", False, position, PART_MASS, note,
                              self.file(file), self.file("meshes/hidden.obj"), rpy,
                              quadratic=quadratic, viscous=viscous))
        if min(cubic.min(), linear.min()) < 0.0:
            raise ValueError("ducts and lamps alone exceed the drag target, lower their Cd")
        hull = parts[0]
        hull.quadratic = 2.0 * cubic / front_area(self.hull)
        hull.viscous = linear / np.diag(skin_area(self.hull))
        for _ in range(20):        # the viscous coefficients of the axes influence each other
            hull.viscous = hull.viscous * linear / straight_drag(self.hull, hull.quadratic,
                                                                 hull.viscous)[1]

        height = float(data["added_mass"]["cylinder_height_m"])
        radius = math.sqrt(3.0 * self.added_mass / (
            CYLINDER_AREA_FACTOR * self.density * math.pi * (2.0 * height + 1.0)))
        parts.append(Part("AddedMass", "cylinder", True, "submerged", False, self.cg, PART_MASS,
                          "added mass only, hidden inside the hull",
                          dimensions={"radius": radius, "height": height}))
        length, width = 0.44, 0.25         # about the size of the hull, matters at the surface
        parts.append(Part("Displacement", "box", False, "submerged", True, self.cb, PART_MASS,
                          "displaced volume, its centre is the centre of buoyancy",
                          dimensions={"xyz": (length, width, self.volume / (length * width))}))
        parts.append(self._mass_part(parts))
        return parts

    def _lamp_centre(self, position, axis):
        """Centre of the lamp housing; its front lies 5 cm ahead of the light origin.

        Stonefish draws the emitting disc of a spot light 0.05 m in front of its origin.
        """
        return position + (0.05 - self.data["lamps"]["housing_length_m"] / 2.0) * axis

    def part_mass_properties(self, part):
        """(mass, CG in body frame, inertia tensor about that CG) as Stonefish computes them."""
        if part.inertia is not None:
            return part.mass, part.position + part.cg, np.diag(part.inertia)
        if part.kind == "cylinder":
            r, h = part.dimensions["radius"], part.dimensions["height"]
            return part.mass, part.position, geometry.solid_cylinder_inertia(part.mass, r, h,
                                                                            (0.0, 0.0, 1.0))
        if part.kind == "box":
            size = np.array(part.dimensions["xyz"])
            return part.mass, part.position, np.diag(
                part.mass / 12.0 * ((size ** 2).sum() - size ** 2))
        if part.name == "Hull":
            mesh = self.hull
        else:
            mesh = self.helper_mesh("duct" if part.name.startswith("Duct") else "lamp")
        volume, centroid, per_density = geometry.solid_properties(
            mesh.transformed(geometry.rpy_to_matrix(*part.mesh_rpy)))
        return part.mass, part.position + centroid, per_density * part.mass / volume

    def _mass_part(self, others):
        """Internal part that brings the sum of all parts to the wanted mass, CG and inertia."""
        rest = self.mass
        moment = self.mass * self.cg
        tensor = np.diag(self.total_inertia())
        for part in others:
            mass, cg, inertia = self.part_mass_properties(part)
            rest -= mass
            moment = moment - mass * cg
            if part.name == "AddedMass":       # Stonefish adds water inertia to these parts
                water, transverse = cylinder_added_mass(density=self.density, **part.dimensions)
                mass += water
                inertia = inertia + np.diag([transverse, transverse, 0.0])
            tensor = tensor - inertia - geometry.point_inertia(mass, cg - self.cg)
        cg = moment / rest
        tensor = tensor - geometry.point_inertia(rest, cg - self.cg)
        return Part("MassProperties", "box", False, "submerged", False, np.zeros(3), rest,
                    "mass, centre of gravity and inertia of the whole vehicle",
                    dimensions={"xyz": (0.1, 0.1, 0.1)}, inertia=np.diag(tensor).copy(), cg=cg)


# --------------------------------------------------------------------------- scenario elements
def vehicle_looks(vehicle):
    """<look> elements used by the robot."""
    return [
        scn.element("look", name=HULL_LOOK, gray=1.0, roughness=0.35, metalness=0.05,
                    texture=vehicle.file("textures/auv_white_albedo.png")),
        scn.element("look", name=HELPER_LOOK, gray=0.05, roughness=0.6, metalness=0.0),
    ]


def _part_element(parent, part):
    scn.comment(parent, part.note)
    node = scn.element("external_part" if part.external else "internal_part", parent,
                       name=part.name, type=part.kind, physics=part.physics,
                       buoyant=part.buoyant)
    if part.kind == "model":
        for tag, file in (("physical", part.mesh_file), ("visual", part.visual_file)):
            box = scn.element(tag, node)
            scn.element("mesh", box, filename=file, scale=1.0)
            scn.transform(box, "origin", (0.0, 0.0, 0.0),
                          part.mesh_rpy if tag == "physical" else (0.0, 0.0, 0.0))
    else:
        scn.element("dimensions", node, **part.dimensions)
        scn.transform(node, "origin", (0.0, 0.0, 0.0))
    scn.element("material", node, name=MATERIAL)
    scn.element("look", node, name=HULL_LOOK if part.kind == "model" else HELPER_LOOK)
    scn.element("mass", node, value=part.mass)
    if part.inertia is not None:
        scn.element("inertia", node, xyz=scn.vec(part.inertia, 7))
        scn.element("cg", node, xyz=scn.vec(part.cg, 7), rpy="0 0 0")
    if part.external:
        scn.element("hydrodynamics", node, quadratic_drag=scn.vec(part.quadratic, 6),
                    viscous_drag=scn.vec(part.viscous, 6))
    scn.transform(node, "compound_transform", part.position)


def _sensor_node(robot, vehicle, name, kind, rate):
    node = scn.element("sensor", robot, name=name, type=kind, rate=float(rate))
    scn.element("link", node, name=vehicle.base_link)
    scn.transform(node, "origin", *vehicle.sensor_mounts()[name])
    return node


def _add_sensors(robot, vehicle, profile):
    data = vehicle.data["sensors"]
    enabled = {name: spec for name, spec in profile.items()
               if isinstance(spec, dict) and spec.get("enabled", False)}
    deg = math.radians

    if "imu" in enabled:
        node = _sensor_node(robot, vehicle, "imu", "imu", enabled["imu"]["rate_hz"])
        d = data["imu"]
        scn.element("range", node,
                    angular_velocity=[deg(x) for x in d["angular_velocity_range_deg_s"]],
                    linear_acceleration=d["linear_acceleration_range_m_s2"])
        scn.element("noise", node, angle=[deg(x) for x in d["angle_noise_deg"]],
                    angular_velocity=[deg(x) for x in d["angular_velocity_noise_deg_s"]],
                    yaw_drift=deg(d["yaw_drift_deg_s"]),
                    linear_acceleration=d["linear_acceleration_noise_m_s2"])
        scn.element("ros_publisher", node, topic=TOPICS["imu"])
    if "pressure" in enabled:
        node = _sensor_node(robot, vehicle, "pressure", "pressure",
                            enabled["pressure"]["rate_hz"])
        scn.element("range", node, pressure=data["pressure"]["range_pa"])
        scn.element("noise", node, pressure=data["pressure"]["noise_pa"])
        scn.element("ros_publisher", node, topic=TOPICS["pressure"])
    if "dvl" in enabled:
        node = _sensor_node(robot, vehicle, "dvl", "dvl", enabled["dvl"]["rate_hz"])
        d = data["dvl"]
        scn.element("specs", node, beam_angle=d["beam_angle_deg"], beam_positive_z=True)
        scn.element("range", node, velocity=d["velocity_range_m_s"],
                    altitude_min=d["altitude_range_m"][0], altitude_max=d["altitude_range_m"][1])
        scn.element("noise", node, velocity=d["velocity_noise_m_s"],
                    altitude=d["altitude_noise_m"])
        scn.element("ros_publisher", node, topic=TOPICS["dvl"],
                    altitude_topic=TOPICS["altitude"])
    if "odometry" in enabled:
        node = _sensor_node(robot, vehicle, "odometry", "odometry",
                            enabled["odometry"]["rate_hz"])
        scn.element("ros_publisher", node, topic=TOPICS["odometry"])

    camera = data["camera"]
    for name, kind in (("camera", "camera"), ("segmentation", "segmentation"),
                       ("depth", "depth_camera")):
        if name not in enabled:
            continue
        spec = enabled[name]
        node = _sensor_node(robot, vehicle, name, kind, spec["rate_hz"])
        scale = float(spec.get("resolution_scale", 1.0))
        specs = {"resolution_x": 2 * round(camera["width_px"] * scale / 2.0),
                 "resolution_y": 2 * round(camera["height_px"] * scale / 2.0),
                 "horizontal_fov": camera["horizontal_fov_deg"]}
        if name == "depth":
            specs.update(depth_min=camera["depth_range_m"][0],
                         depth_max=camera["depth_range_m"][1])
            scn.element("specs", node, **specs)
        else:
            scn.element("specs", node, **specs)
            scn.element("rendering", node, near=camera["range_m"][0], far=camera["range_m"][1])
        scn.element("ros_publisher", node, topic=TOPICS[name])
    if "fls" in enabled:
        node = _sensor_node(robot, vehicle, "fls", "fls", enabled["fls"]["rate_hz"])
        d = data["fls"]
        scn.element("specs", node, beams=d["beams"], bins=d["bins"],
                    horizontal_fov=d["horizontal_fov_deg"], vertical_fov=d["vertical_fov_deg"],
                    output_format="uint8")
        scn.element("settings", node, range_min=d["range_m"][0], range_max=d["range_m"][1],
                    gain=d["gain"])
        scn.element("noise", node, multiplicative=d["noise_multiplicative"],
                    additive=d["noise_additive"])
        scn.element("display", node, colormap="hot")
        scn.element("ros_publisher", node, topic=TOPICS["fls"])


def _add_thrusters(robot, vehicle):
    model = vehicle.thruster_model
    for thruster in vehicle.thrusters:
        right = thruster.right_handed
        scn.comment(robot, f"{thruster.name}: {thruster.label}")
        node = scn.element("actuator", robot, name=thruster.name, type="thruster")
        scn.element("link", node, name=vehicle.base_link)
        scn.transform(node, "origin", thruster.position, thruster.rpy)
        scn.element("specs", node, max_setpoint=model.max_speed * 2.0 * math.pi,
                    inverted_setpoint=not right, normalized_setpoint=True)
        propeller = scn.element("propeller", node, diameter=model.diameter, right=right)
        scn.element("mesh", propeller, scale=1.0, filename=vehicle.file(
            f"meshes/propeller_{'right' if right else 'left'}.obj"))
        scn.element("material", propeller, name=MATERIAL)
        scn.element("look", propeller, name=HULL_LOOK)
        rotor = scn.element("rotor_dynamics", node, type="first_order")
        scn.element("time_constant", rotor, value=model.time_constant)
        thrust = scn.element("thrust_model", node, type="fluid_dynamics")
        scn.element("thrust_coeff", thrust, forward=scn.num(model.kt_forward, 7),
                    reverse=scn.num(model.kt_reverse, 7))
        scn.element("torque_coeff", thrust, value=model.kq)
        scn.element("watchdog", node, timeout=model.watchdog)


def lamp_rows(vehicle, lighting=None):
    """Lamps of a lighting profile as dictionaries with the columns of rig/lamps_*.csv.

    `lighting` is a profile from environment/lighting (its `lamps` entry selects the mount, the
    cone angle and a scale per lamp); None gives the lamps of the vehicle file at full power.
    The flux is the one of the real lamps, without live_flux_factor.
    """
    data = vehicle.data["lamps"]
    settings = (lighting or {}).get("lamps", {})
    scale = settings.get("scale", {})
    rows = []
    for side, (position, axis) in vehicle.lamp_mounts(settings.get("mount")).items():
        rpy = geometry.rpy_for_z_axis(axis)
        rows.append({
            "name": f"lamp_{side}",
            "x": position[0], "y": position[1], "z": position[2],
            "roll": rpy[0], "pitch": rpy[1], "yaw": rpy[2],
            "radius_m": float(data["radius_m"]),
            "cone_deg": float(settings.get("cone_deg", data["cone_deg"])),
            "lumens": float(data["luminous_flux_lm"]) * float(scale.get(side, 1.0)),
            "color_temperature_k": float(data["color_temperature_k"]),
        })
    return rows


def camera_row(vehicle):
    """Mount and optics of the colour camera with the columns of rig/camera.csv."""
    data = vehicle.data["sensors"]["camera"]
    position, rpy = vehicle.sensor_mounts()["camera"]
    return {"width": int(data["width_px"]), "height": int(data["height_px"]),
            "hfov_deg": float(data["horizontal_fov_deg"]),
            "x": position[0], "y": position[1], "z": position[2],
            "roll": rpy[0], "pitch": rpy[1], "yaw": rpy[2],
            "near": float(data["range_m"][0]), "far": float(data["range_m"][1])}


def csv_text(rows):
    """CSV text of a list of dictionaries with equal keys."""
    header = list(rows[0])
    lines = [",".join(header)]
    for row in rows:
        lines.append(",".join(str(row[k]) if isinstance(row[k], (str, int))
                              else scn.num(row[k]) for k in header))
    return "\n".join(lines) + "\n"


def _add_lamps(robot, vehicle, lighting):
    factor = float(vehicle.data["lamps"]["live_flux_factor"])
    scn.comment(robot, f"Luminous flux in lumens, {scn.num(factor)} x the real lamps: see "
                       "live_flux_factor in vehicle.yaml")
    for row in lamp_rows(vehicle, lighting):
        side = row["name"].split("_")[1]
        if row["lumens"] <= 0.0:
            continue
        node = scn.element("light", robot, name=row["name"])
        scn.element("specs", node, radius=row["radius_m"], cone_angle=row["cone_deg"],
                    illuminance=factor * row["lumens"])
        scn.element("color", node, temperature=row["color_temperature_k"])
        scn.element("link", node, name=vehicle.base_link)
        scn.transform(node, "origin", (row["x"], row["y"], row["z"]),
                      (row["roll"], row["pitch"], row["yaw"]))
        scn.element("ros_service", node, topic=TOPICS[f"light_{side}"])


def robot_element(vehicle, sensors, lighting=None, position="$(arg xyz)", rpy="$(arg rpy)"):
    """Complete <robot> element.

    `sensors` is a profile from environment/sensors, `lighting` one from environment/lighting.
    `position` and `rpy` are the pose of the body frame in the world (metres, radians).
    """
    robot = scn.element("robot", name=vehicle.robot_name, fixed=False, self_collisions=False)
    scn.comment(robot, "One part per physical property: see the header of auvsim/vehicle.py")
    base = scn.element("base_link", robot, name=vehicle.base_link, type="compound",
                       physics="submerged", buoyant=True)
    for part in vehicle.compound_parts():
        _part_element(base, part)
    _add_sensors(robot, vehicle, sensors)
    scn.comment(robot, "Setpoint array index = order of the actuators, T1 to T8")
    _add_thrusters(robot, vehicle)
    if sensors.get("lamps", {}).get("enabled", True):
        _add_lamps(robot, vehicle, lighting)
    scn.transform(robot, "world_transform", (0, 0, 0))
    pose = robot[-1]
    pose.set("xyz", position if isinstance(position, str) else scn.vec(position))
    pose.set("rpy", rpy if isinstance(rpy, str) else scn.vec(rpy))
    scn.element("ros_subscriber", robot, thrusters=TOPICS["setpoints"])
    scn.element("ros_publisher", robot, thrusters=TOPICS["thruster_state"])
    return robot


# --------------------------------------------------------------------------- thrusters.yaml
def _yaml_number(value, digits=9):
    """Decimal text that every YAML parser reads as a float ("1e-05" would become a string)."""
    text = f"{round(float(value), digits):.{digits}f}".rstrip("0")
    return "0.0" if text in ("-0.", "0.") else text + "0" * text.endswith(".")


def _yaml_list(values, digits=9):
    return "[" + ", ".join(_yaml_number(v, digits) for v in values) + "]"


def thrusters_yaml(vehicle):
    """Text of ros2_ws/src/auv_control/config/thrusters.yaml."""
    model = vehicle.thruster_model
    buoyancy = vehicle.data["hydrostatics"]["net_buoyancy_n"]

    def entry(key, value, note="", indent=""):
        line = f"{indent}{key}: {value}"
        return f"{line:<40}# {note}" if note else line

    lines = [
        "# Thruster geometry, thrust model and allocation matrix of the vehicle.",
        "# GENERATED by simulation/scripts/generate_vehicle.py from",
        f"# simulation/vehicles/{vehicle.name}/vehicle.yaml - do not edit by hand.",
        "# No value was measured on the real robot; the sources are listed in vehicle.yaml.",
        "#",
        "# Frame: body FRD (x forward, y right, z down), origin at the hull centre. SI units.",
        "# A positive setpoint u in [-1, 1] gives a force along +direction:",
        "#   n = u * max_speed_rps                                    rotor speed [rev/s]",
        "#   F = kt * water_density * n * |n| * propeller_diameter^4  static force [N]",
        "#       kt = kt_forward for u >= 0, kt_reverse for u < 0",
        "#   Q = kq * water_density * n * |n| * propeller_diameter^5  reaction torque [N m],",
        "#       about -direction for a right-handed and +direction for a left-handed propeller",
        "# Moving through the water along +direction lowers the thrust (not included here).",
        "",
        "format_version: 1",
        f"vehicle: {vehicle.name}",
        "",
        entry("water_density_kg_m3", _yaml_number(vehicle.density)),
        entry("mass_kg", _yaml_number(vehicle.mass, 5),
              "includes the water in the flooded fairing"),
        entry("added_mass_kg", _yaml_number(vehicle.added_mass),
              "the simulator uses one value for all axes"),
        entry("center_of_gravity_m", _yaml_list(vehicle.cg)),
        entry("center_of_buoyancy_m", _yaml_list(vehicle.cb)),
        entry("net_buoyancy_n", _yaml_number(buoyancy), "positive = floats up"),
        entry("inertia_kg_m2", _yaml_list(vehicle.total_inertia(), 4),
              "about the CG, with added inertia"),
        "",
        "thruster_model:",
        entry("propeller_diameter_m", _yaml_number(model.diameter), indent="  "),
        entry("max_speed_rps", _yaml_number(model.max_speed, 7), "rotor speed at |u| = 1", "  "),
        entry("max_speed_rad_s", _yaml_number(model.max_speed * 2.0 * math.pi, 6),
              "unit of ThrusterState.setpoint", "  "),
        entry("kt_forward", _yaml_number(model.kt_forward), indent="  "),
        entry("kt_reverse", _yaml_number(model.kt_reverse), indent="  "),
        entry("kq", _yaml_number(model.kq), indent="  "),
        entry("max_force_forward_n", _yaml_number(model.max_forward, 6), indent="  "),
        entry("max_force_reverse_n", _yaml_number(model.max_reverse, 6), indent="  "),
        entry("max_torque_nm", _yaml_number(model.torque(1.0), 6), indent="  "),
        entry("time_constant_s", _yaml_number(model.time_constant),
              "first-order rotor speed", "  "),
        entry("watchdog_timeout_s", _yaml_number(model.watchdog),
              "the simulator stops a silent thruster", "  "),
        "",
        "# Order = index in /auv/thrusters/setpoints",
        "thrusters:",
    ]
    for thruster in vehicle.thrusters:
        lines += [
            f"  - name: {thruster.name}",
            f"    label: {thruster.label}",
            f"    position_m: {_yaml_list(thruster.position)}",
            f"    direction: {_yaml_list(thruster.direction)}",
            f"    handedness: {'right' if thruster.right_handed else 'left'}",
        ]
    lines += [
        "",
        "# wrench = matrix * [F1 .. F8]: force [N] and moment about the CENTRE OF GRAVITY [N m],",
        "# body FRD. The moment rows contain lever arm x force plus the reaction torque,",
        "# linearised with the forward coefficients (Q/F = kq * propeller_diameter / kt_forward =",
        f"# {_yaml_number(model.torque_per_force, 6)} m). In reverse the real reaction torque is "
        "larger by kt_forward / kt_reverse.",
        "allocation_matrix:",
        "  reference_point: center_of_gravity",
        "  rows: [Fx, Fy, Fz, Mx, My, Mz]",
        f"  columns: [{', '.join(t.name for t in vehicle.thrusters)}]",
        "  matrix:",
    ]
    lines += ["    - [" + ", ".join(f"{_yaml_number(v):>12}" for v in row) + "]"
              for row in vehicle.allocation_matrix()]
    return "\n".join(lines) + "\n"
