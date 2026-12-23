#!/usr/bin/env python3
"""Self-test of auv_sim_tool on the machine it will be used on.

Writes two small scenes (a box-shaped vehicle, a pipe made of cylinders) into a temporary folder, runs the
`dynamics` and `capture` commands and compares the results with formulas and with known geometry.
Nothing from the project except the program itself is needed.

Examples
  python3 simulation/scripts/sim_tool/selftest.py --tool simulation/scripts/sim_tool/build/auv_sim_tool
  python3 simulation/scripts/sim_tool/selftest.py --tool ... --no-graphics
"""

import argparse
import csv
import math
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

RHO, G = 1025.0, 9.81
MASS, VOLUME, ADDED_RADIUS = 17.477, 0.0172, 0.0914
HULL = (0.58, 0.48, 0.17)                                     # box used for drag, full lengths [m]
CD, CF = (1.4, 1.6, 1.9), (0.011, 0.017, 0.12)                # quadratic and viscous coefficients per axis
WIDTH, HEIGHT, HFOV, LABEL_SCALE, SEABED = 600, 400, 90.0, 3, 12.0
POSES = {"a": (0.2, 0.05, 10.9, 0.02, -0.03, 0.05), "b": (1.0, -0.6, 10.6, -0.05, 0.04, 0.6)}
MOUNT = (0.3, 0.0, 0.0, 0.959931089, 0.0, 1.570796327)        # camera on the body, 35 degrees downwards

ENVIRONMENT = f"""  <environment>
    <ned latitude="10.0" longitude="106.0"/>
    <ocean><water density="{RHO}" jerlov="0.3"/><waves height="0.0"/>
      <current type="uniform"><velocity xyz="0.3 0.1 0.0"/></current></ocean>
    <atmosphere><sun azimuth="35.0" elevation="60.0"/></atmosphere>
  </environment>
  <materials><material name="Any" density="1000.0" restitution="0.3"/></materials>
"""
failures = []


def check(name, passed, detail):
    """Print one result and remember failures."""
    print(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}")
    if not passed:
        failures.append(name)


def write(path, text):
    """Text file with LF line endings."""
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def write_csv(path, rows):
    write(path, "\n".join(",".join(str(cell) for cell in row) for row in rows) + "\n")


# ------------------------------------------------------------------------------------ vehicle scene
def vehicle_scene(folder):
    """A box with the usual recipe: drag, added mass, displacement and mass in separate parts."""
    corners = [(x * 0.005, y * 0.035, z * 0.01) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    faces = [((0, 1, 3), (0, 3, 2), 1), ((4, 7, 5), (4, 6, 7), 2), ((0, 5, 1), (0, 4, 5), 3),
             ((2, 3, 7), (2, 7, 6), 4), ((0, 2, 6), (0, 6, 4), 5), ((1, 7, 3), (1, 5, 7), 6)]
    lines = ["v %f %f %f" % c for c in corners]
    lines += ["vn -1 0 0", "vn 1 0 0", "vn 0 -1 0", "vn 0 1 0", "vn 0 0 -1", "vn 0 0 1"]
    for *triangles, normal in faces:
        lines += ["f " + " ".join(f"{i + 1}//{normal}" for i in t) for t in triangles]
    write(folder / "propeller.obj", "\n".join(lines) + "\n")

    s = math.sqrt(0.5)
    layout = [((0.194, -0.192), (s, s, 0), True), ((0.194, 0.192), (s, -s, 0), False),
              ((-0.194, -0.192), (s, -s, 0), False), ((-0.194, 0.192), (s, s, 0), True),
              ((0.058, -0.18), (0, 0, 1), False), ((0.058, 0.18), (0, 0, 1), True),
              ((-0.058, -0.18), (0, 0, 1), True), ((-0.058, 0.18), (0, 0, 1), False)]
    thrusters = ""
    for i, ((x, y), d, right) in enumerate(layout, 1):
        yaw = 0.0 if d[2] else math.atan2(d[1], d[0])
        thrusters += f"""
    <actuator name="T{i}" type="thruster"><link name="base_link"/>
      <origin xyz="{x} {y} 0.021" rpy="0 {-math.asin(d[2]):.9f} {yaw:.9f}"/>
      <specs max_setpoint="366.519" inverted_setpoint="{str(not right).lower()}" normalized_setpoint="true"/>
      <propeller diameter="0.077" right="{str(right).lower()}"><mesh filename="propeller.obj" scale="1.0"/>
        <material name="Any"/><look name="grey"/></propeller>
      <rotor_dynamics type="first_order"><time_constant value="0.2"/></rotor_dynamics>
      <thrust_model type="fluid_dynamics"><thrust_coeff forward="0.0938" reverse="0.0732"/><torque_coeff value="0.015"/></thrust_model>
      <watchdog timeout="0.5"/></actuator>"""

    def part(kind, name, shape, physics, buoyant, extra, xyz):
        return (f'<{kind}_part name="{name}" {shape[0]} physics="{physics}" buoyant="{buoyant}">{shape[1]}'
                f'<origin xyz="0 0 0" rpy="0 0 0"/><material name="Any"/><look name="grey"/>{extra}'
                f'<compound_transform xyz="{xyz}" rpy="0 0 0"/></{kind}_part>\n')

    def box(x, y, z):
        return 'type="box"', f'<dimensions xyz="{x} {y} {z:.9f}"/>'

    def scene(volume):
        body = part("external", "Hull", box(*HULL), "floating", "false", '<mass value="0.01"/><hydrodynamics '
                    f'quadratic_drag="{CD[0]} {CD[1]} {CD[2]}" viscous_drag="{CF[0]} {CF[1]} {CF[2]}"/>', "0 0 0.021")
        body += part("external", "AddedMass", ('type="cylinder"', f'<dimensions radius="{ADDED_RADIUS}" height="0.05"/>'),
                     "submerged", "false", '<mass value="0.01"/><hydrodynamics quadratic_drag="0 0 0" viscous_drag="0 0 0"/>', "0 0 0.021")
        body += part("internal", "Displacement", box(0.5, 0.42, volume / 0.21), "submerged", "true", '<mass value="0.01"/>', "0 0 0.001")
        body += part("internal", "Mass", box(0.1, 0.1, 0.1), "submerged", "false",
                     f'<mass value="{MASS - 0.03}"/><inertia xyz="0.40 0.65 0.95"/><cg xyz="0 0 0" rpy="0 0 0"/>', "0 0 0.021")
        return f"""<?xml version="1.0"?>
<scenario>
{ENVIRONMENT}  <looks><look name="grey" gray="0.4" roughness="0.8"/></looks>
  <static name="seabed_plane" type="plane"><material name="Any"/><look name="grey"/><world_transform xyz="0 0 {SEABED}" rpy="0 0 0"/></static>
  <robot name="auv" fixed="false" self_collisions="false">
    <base_link name="base_link" type="compound" physics="submerged" buoyant="true">
{body}    </base_link>
    <sensor name="pressure" type="pressure" rate="20.0"><link name="base_link"/><origin xyz="0 0 0" rpy="0 0 0"/></sensor>{thrusters}
    <light name="lamp"><specs radius="0.03" cone_angle="70" illuminance="3000"/><color temperature="5600"/><origin xyz="0.2 0.3 0" rpy="0 1 0"/><link name="base_link"/></light>
    <world_transform xyz="0 0 5" rpy="0 0 0"/>
  </robot>
</scenario>
"""

    write(folder / "vehicle.scn", scene(VOLUME))
    write(folder / "vehicle_neutral.scn", scene(MASS / RHO))
    names = ["t"] + [f"u{i}" for i in range(1, 9)]
    write_csv(folder / "schedule.csv", [names, [1.0] + [0.6] * 4 + [0] * 4])


def drag(axis, speed):
    """Closed form of the damping force of the box: cubic form drag plus linear skin drag."""
    x, y, z = HULL
    front = (y * z, x * z, x * y)[axis]
    side = 2 * ((x * y + x * z), (x * y + y * z), (x * z + y * z))[axis]
    return 0.5 * RHO * CD[axis] * front * speed ** 3 + RHO * CF[axis] * side * speed


def read_log(path):
    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    data = np.array([[float(c) if c else math.nan for c in row] for row in rows[1:]])
    return {name: data[:, i] for i, name in enumerate(rows[0])}


def test_dynamics(run, folder):
    """Free body, steady surge, watchdog, currents, repeatability."""
    def dynamics(name, scene, *extra):
        out = folder / f"{name}.csv"
        code, text = run(["dynamics", "--data", folder, "--scenario", folder / scene, "--out", out, *extra], graphics=False)
        if code != 0:
            raise SystemExit(f"FAIL  dynamics ended with code {code}\n{text[-2000:]}")
        return read_log(out)

    free = dynamics("free", "vehicle.scn", "--info", folder / "info.json")
    added = RHO * math.pi * ADDED_RADIUS ** 2 * (2 * 0.05 + 1) / 3 * (math.pi / 16 / math.sin(math.pi / 16))
    net, speed, rise, heights = RHO * VOLUME * G - MASS * G, 0.0, 0.0, [0.0]
    for step in range(1, 20001):
        speed += (net - drag(2, speed)) / (MASS + added) * 0.001
        rise += speed * 0.001
        if step % 20 == 0:
            heights.append(rise)
    error = float(np.abs((5.0 - free["z"]) - np.array(heights)).max())
    check("free body rises like the 1-D formula", error < 0.005, f"{5 - free['z'][-1]:.4f} m in 20 s, largest difference {error * 1000:.2f} mm")
    check("no thrust without a schedule", all(np.all(free[f"th{i}"] == 0) for i in range(1, 9)), "th1..th8 = 0")
    offset = float(np.abs(free["pressure"] - RHO * G * free["z"]).max())
    check("pressure sensor", offset < 30, f"largest difference to rho g z: {offset:.1f} Pa")
    check("missing sensors give empty cells", np.isnan(free["dvl_alt"]).all() and np.isnan(free["imu_roll"]).all(), "imu and dvl columns empty")

    surge = dynamics("surge", "vehicle_neutral.scn", "--schedule", folder / "schedule.csv", "--duration", 25)
    force = math.sqrt(0.5) * sum(surge[f"th{i}"][-1] for i in range(1, 5))
    wanted = drag(0, surge["u"][-1])
    check("steady surge: thrust equals drag", abs(force / wanted - 1) < 0.01, f"{surge['u'][-1]:.4f} m/s, thrust {force:.3f} N, drag formula {wanted:.3f} N")

    once = dynamics("watchdog", "vehicle.scn", "--schedule", folder / "schedule.csv", "--duration", 4, "--send", "once", "--log-dt", 0.01)
    active = once["t"][once["sp1"] > 0]
    check("watchdog stops a silent operator", active.size > 0 and 1.45 <= active[-1] <= 1.55 and once["sp1"][-1] == 0,
          f"command sent at 1.00 s, setpoint active until {active[-1] if active.size else math.nan:.2f} s (timeout 0.5 s)")

    drift = dynamics("current", "vehicle_neutral.scn", "--currents", 1, "--duration", 120)
    still = dynamics("still", "vehicle_neutral.scn", "--duration", 120)
    check("currents move the vehicle only when enabled", drift["x"][-1] > 25 and abs(still["x"][-1]) < 0.1,
          f"after 120 s x = {drift['x'][-1]:.1f} m with 0.3 m/s, {still['x'][-1]:.3f} m without")

    first = folder / "current_first.csv"
    first.write_bytes((folder / "current.csv").read_bytes())
    dynamics("current", "vehicle_neutral.scn", "--currents", 1, "--duration", 120)
    check("same command, same log", first.read_bytes() == (folder / "current.csv").read_bytes(), "files are identical")


# ------------------------------------------------------------------------------------ pipe scene
def pipe_scene(folder):
    """Seabed plane, pipe, thin crack, corrosion patch, two rocks; all sizes known."""
    rng = np.random.default_rng(1)
    noise = np.kron(rng.random((64, 64)), np.ones((8, 8)))[..., None]
    for name, colour in (("sand", (0.8, 0.7, 0.5)), ("coat", (0.6, 0.6, 0.55))):
        Image.fromarray(np.uint8(255 * (0.4 + 0.6 * noise) * np.array(colour))).save(folder / f"{name}.png")

    def box(name, size, xyz, look, yaw=0.0):
        return (f'  <static name="{name}" type="box"><dimensions xyz="{size}"/><material name="Any"/>'
                f'<look name="{look}" uv_mode="1"/><world_transform xyz="{xyz}" rpy="0 0 {yaw}"/></static>\n')

    scene = f"""<?xml version="1.0"?>
<scenario>
{ENVIRONMENT}  <looks>
    <look name="sand" gray="1.0" roughness="0.9" texture="sand.png"/><look name="coat" gray="1.0" roughness="0.6" texture="coat.png"/>
    <look name="rust" rgb="0.35 0.12 0.04" roughness="0.9"/><look name="dark" gray="0.03" roughness="0.9"/>
  </looks>
  <static name="seabed_plane" type="plane"><material name="Any"/><look name="sand" uv_scale="2.0"/><world_transform xyz="0 0 {SEABED}" rpy="0 0 0"/></static>
"""
    for i in range(3):
        scene += (f'  <static name="pipe_section_{i:04d}" type="cylinder"><dimensions radius="0.25" height="4.98"/><material name="Any"/>'
                  f'<look name="coat"/><world_transform xyz="{5 * i} 0 11.8" rpy="0 1.5707963 0"/></static>\n')
    scene += box("crack_0001", "0.5 0.004 0.01", "1.2 0.02 11.5495", "dark", 0.3)
    scene += box("corrosion_0001", "0.2 0.15 0.01", "3.2 0 11.5505", "rust")
    scene += box("rock_0001", "0.4 0.3 0.4", "2.0 1.0 11.8", "rust", 0.5) + box("rock_0002", "0.3 0.3 0.6", "3.0 -0.9 11.7", "sand", 0.2)
    write(folder / "pipe.scn", scene + "</scenario>\n")

    pose = ["x", "y", "z", "roll", "pitch", "yaw"]
    write_csv(folder / "camera.csv", [["width", "height", "hfov_deg", *pose, "near", "far"], [WIDTH, HEIGHT, HFOV, *MOUNT, 0.05, 200]])
    lamp = ["name", *pose, "radius_m", "cone_deg", "lumens", "color_temperature_k"]
    left = ["lamp_left", 0.235, -0.36, -0.04, 0, 0.985674639, 0.308444208, 0.03, 70, 3000, 5600]
    right = ["lamp_right", 0.235, 0.36, -0.04, 0, 0.985674639, -0.308444208, 0.03, 70, 3000, 5600]
    write_csv(folder / "lamps.csv", [lamp, left, right])
    write_csv(folder / "lamps_left.csv", [lamp, left])
    head = ["name", "jerlov", "particles", "sun_azimuth_deg", "sun_elevation_deg", "exposure_ev", "settle_frames", "exposure_mode", "exposure_value"]
    write_csv(folder / "conditions.csv", [
        head, ["clear", 0.05, 0, 35, 60, 0, 0, "auto", 0], ["turbid", 0.42, 0, 35, 60, 0, 0, "fixed", 0.0015],
        ["snow", 0.42, 1, 35, 60, 0, 0, "fixed", 0.0015], ["night", 0.3, 0, 35, -3, 0, 0, "capped", 0.002],
        ["clear_200", 0.05, 0, 35, 60, 0, 200, "auto", 0], ["night_200", 0.3, 0, 35, -3, 0, 200, "capped", 0.002]])
    jobs = [["sample_id", *pose, "conditions"], ["a1", *POSES["a"], "clear|turbid|snow|night|clear_200|night_200"],
            ["b1", *POSES["b"], "clear|turbid|snow|night"], ["a2", *POSES["a"], "night|snow|turbid|clear"]]
    write_csv(folder / "jobs.csv", jobs)
    write_csv(folder / "jobs_lamp.csv", [jobs[0], ["a1", *POSES["a"], "night"]])


def rotation(roll, pitch, yaw):
    """Body to world matrix, Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def picture(path):
    with Image.open(path) as image:
        return np.asarray(image).astype(np.int64)


def test_capture(run, folder):
    """Pose, labels, depth, repeatability, exposure, particles, lamps."""
    def capture(name, jobs, lamps):
        out = folder / name
        code, text = run(["capture", "--data", folder, "--scenario", folder / "pipe.scn", "--jobs", folder / jobs, "--conditions", folder / "conditions.csv",
                          "--camera", folder / "camera.csv", "--lamps", folder / lamps, "--out", out, "--label-scale", LABEL_SCALE], graphics=True)
        if code != 0:
            raise SystemExit(f"FAIL  capture ended with code {code}\n{text[-2000:]}")
        with open(out / "capture_log.csv", encoding="utf-8", newline="") as handle:
            return out, {(r["sample_id"], r["condition"]): r for r in csv.DictReader(handle)}

    out, log = capture("out", "jobs.csv", "lamps.csv")
    with open(out / "objects.csv", encoding="utf-8", newline="") as handle:
        names = {int(r["object_id"]): r["entity_name"] for r in csv.DictReader(handle)}
    names[0] = "background"
    focal = WIDTH / 2 / math.tan(math.radians(HFOV) / 2)
    shift = turn = depth_error = 0.0
    tested, wrong = 0, []
    for sample, key in (("a1", "a"), ("b1", "b")):
        body = rotation(*POSES[key][3:])
        axes, centre = body @ rotation(*MOUNT[3:]), np.array(POSES[key][:3]) + body @ np.array(MOUNT[:3])
        row = log[sample, "clear"]
        shift = max(shift, float(np.linalg.norm(np.array([float(row[f"cam_{c}"]) for c in "xyz"]) - centre)))
        logged = np.array([[float(row[f"cam_r{i}{j}"]) for j in range(3)] for i in range(3)])
        turn = max(turn, float(np.abs(logged - axes).max()))
        ids = picture(out / "labels" / f"{sample}.png")
        ids = ids[..., 0] * 256 + ids[..., 1]
        depth = picture(out / "depth" / f"{sample}.png")
        depth = (depth[..., 0] * 65536 + depth[..., 1] * 256 + depth[..., 2]) / 10000.0
        points = [("crack_0001", (1.2, 0.02, 11.5445)), ("corrosion_0001", (3.2, 0.0, 11.5455)), ("pipe_section_0000", (1.8, 0.0, 11.55)),
                  ("pipe_section_0001", (4.3, 0.0, 11.55)), ("seabed_plane", (2.3, 1.9, SEABED)), ("seabed_plane", (3.0, -1.8, SEABED))]
        for name, point in points:
            q = axes.T @ (np.array(point) - centre)
            u, v = focal * q[0] / q[2] + WIDTH / 2, focal * q[1] / q[2] + HEIGHT / 2
            if q[2] <= 0 or not (0 <= u < WIDTH and 0 <= v < HEIGHT):
                continue  # not in this picture
            tested += 1
            found = names.get(int(ids[int(v * LABEL_SCALE), int(u * LABEL_SCALE)]))
            if found != name:
                wrong.append(f"{sample}: {found} instead of {name}")
        rows, columns = np.mgrid[0:HEIGHT, 0:WIDTH]
        rays = np.stack([(columns + 0.5 - WIDTH / 2) / focal, (rows + 0.5 - HEIGHT / 2) / focal, np.ones_like(rows)], -1) @ axes.T
        with np.errstate(divide="ignore"):
            plane = (SEABED - centre[2]) / rays[..., 2]
        seabed = (np.vectorize(names.get)(ids[1::3, 1::3]) == "seabed_plane") & (plane > 0) & (plane < 15)
        depth_error = max(depth_error, float(np.percentile(np.abs(depth - plane)[seabed], 99)))
    check("camera is where it was asked to be", shift < 1e-6 and turn < 1e-6, f"{shift:.1e} m, {turn:.1e} in the rotation matrix")
    check("labels decode to the right objects", tested >= 10 and not wrong, f"{tested} known points in the two pictures, {len(wrong)} wrong {'; '.join(wrong)}".rstrip())
    check("depth of the seabed", depth_error < 0.005, f"99 % of the pixels within {depth_error * 1000:.2f} mm")

    def same(first, second):
        return all((out / folder_ / f"{first}.png").read_bytes() == (out / folder_ / f"{second}.png").read_bytes()
                   for folder_ in ("clear", "turbid", "snow", "night", "labels", "depth"))

    check("same pose twice gives identical files", same("a1", "a2"), "other pose in between, conditions in reverse order, with particles")
    for condition in ("clear", "night"):
        direct, waited = log["a1", condition], log["a1", condition + "_200"]
        ratio = abs(float(direct["exposure_auto"]) / float(waited["exposure_auto"]) - 1)
        difference = np.abs(picture(out / condition / "a1.png") - picture(out / f"{condition}_200" / "a1.png")).mean()
        check(f"converged exposure ({condition}) equals 200 awaited frames", ratio < 1e-4 and difference < 0.05,
              f"relative difference {ratio:.1e}, pictures differ by {difference:.5f} grey levels")
    worst = max(float(r["frame_difference"]) for r in log.values() if r["frames"] == "2")
    check("a second frame changes nothing", worst < 0.01, f"largest difference {worst:.4f} grey levels")
    a, b = (np.abs(picture(out / "snow" / f"{s}.png") - picture(out / "turbid" / f"{s}.png")).sum(-1) > 25 for s in ("a1", "b1"))
    overlap = (a & b).sum() / max(1, (a | b).sum())
    check("particles differ between poses", a.sum() > 50 and b.sum() > 50 and overlap < 0.1, f"{a.sum()} and {b.sum()} bright pixels, overlap {overlap:.3f}")
    change = np.abs(picture(out / "clear" / "a1.png") - picture(out / "turbid" / "a1.png")).mean()
    check("water type changes the picture", change > 5, f"{change:.1f} grey levels between clear and turbid")
    single, _ = capture("out_lamp", "jobs_lamp.csv", "lamps_left.csv")
    both, one = picture(out / "night" / "a1.png"), picture(single / "night" / "a1.png")
    half = WIDTH // 2
    lost_left, lost_right = both[:, :half].mean() - one[:, :half].mean(), both[:, half:].mean() - one[:, half:].mean()
    check("lamp file changes the picture", lost_right > lost_left and lost_right > 1, f"without the right lamp: left half -{lost_left:.1f}, right half -{lost_right:.1f} grey levels")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tool", required=True, help="path of the auv_sim_tool program")
    parser.add_argument("--runner", default="", help="command put in front of programs that use the graphics card")
    parser.add_argument("--work", help="folder for the test files (default: a temporary one that is removed)")
    parser.add_argument("--no-graphics", action="store_true", help="only the dynamics command")
    args = parser.parse_args()
    tool = Path(args.tool).resolve()
    if not tool.is_file():
        parser.error(f"{tool} does not exist")

    def run(command, graphics):
        full = (shlex.split(args.runner) if graphics else []) + [str(tool)] + [str(part) for part in command]
        result = subprocess.run(full, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", check=False)
        return result.returncode, result.stdout

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        folder = Path(args.work or temporary).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        vehicle_scene(folder)
        test_dynamics(run, folder)
        if not args.no_graphics:
            pipe_scene(folder)
            test_capture(run, folder)
    print(f"{len(failures)} check(s) failed" if failures else "all checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
