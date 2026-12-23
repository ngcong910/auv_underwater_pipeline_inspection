"""Writing and checking Stonefish scenario files (.scn, XML).

The simulator accepts many mistakes silently: an unknown material becomes the first material, an
unknown look becomes plain grey, a vector with a missing number is ignored.  `check_scenario`
finds these before the simulator starts.
"""

import math
import os
import re
import xml.etree.ElementTree as ElementTree

FILE_ATTRIBUTES = {"filename", "texture", "normal_map", "temperature_map"}
NUMBER_ATTRIBUTES = {
    "additive": 1, "altitude": 1, "altitude_max": 1, "altitude_min": 1, "angle": 3,
    "angular_velocity": 3, "azimuth": 1, "beam_angle": 1, "beams": 1, "bins": 1, "cone_angle": 1,
    "density": 1, "depth_max": 1, "depth_min": 1, "diameter": 1, "dynamic": 1, "elevation": 1,
    "far": 1, "forward": 1, "gain": 1, "gray": 1, "height": 1, "horizontal_fov": 1,
    "illuminance": 1, "jerlov": 1, "latitude": 1, "linear_acceleration": 3, "longitude": 1,
    "max_setpoint": 1, "metalness": 1, "multiplicative": 1, "near": 1, "pressure": 1,
    "prescaler": 1, "quadratic_drag": 3, "radius": 1, "range_max": 1, "range_min": 1, "rate": 1,
    "reflectivity": 1, "resolution_x": 1, "resolution_y": 1, "restitution": 1, "reverse": 1,
    "rgb": 3, "roughness": 1, "rpy": 3, "scale": 1, "scalex": 1, "scaley": 1, "static": 1,
    "temperature": 1, "timeout": 1, "uv_mode": 1, "uv_scale": 1, "vertical_fov": 1,
    "viscous_drag": 3, "xyz": 3, "yaw_drift": 1,
}
POSITIVE_ATTRIBUTES = {"density", "diameter", "radius", "max_setpoint", "scale", "prescaler"}


# --------------------------------------------------------------------------- writing
def num(value, digits=9):
    """Shortest decimal text with up to `digits` significant digits; refuses nan and inf."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{value} cannot be written to a scenario")
    text = f"{number:.{digits}g}"
    return "0" if text == "-0" else text


def vec(values, digits=9):
    """Numbers separated by spaces."""
    return " ".join(num(v, digits) for v in values)


def boolean(value):
    """XML text of a truth value."""
    return "true" if value else "false"


def _text(value):
    if isinstance(value, bool):
        return boolean(value)
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return num(value)
    if hasattr(value, "ndim") and value.ndim == 0:
        return num(value)
    return vec(value)


def element(tag, parent=None, **attributes):
    """New element with formatted attributes, appended to `parent` when given."""
    node = ElementTree.Element(tag, {k: _text(v) for k, v in attributes.items()})
    if parent is not None:
        parent.append(node)
    return node


def comment(parent, text):
    """Append an XML comment."""
    parent.append(ElementTree.Comment(f" {text} "))


def transform(parent, tag, position, rpy=(0.0, 0.0, 0.0)):
    """Append <tag xyz rpy>; metres and radians."""
    return element(tag, parent, xyz=vec(position), rpy=vec(rpy))


def to_text(root, header=""):
    """Indented XML text with an XML declaration and an optional header comment."""
    ElementTree.indent(root, space="  ")
    body = ElementTree.tostring(root, encoding="unicode", short_empty_elements=True)
    body = body.replace(" />", "/>")
    top = '<?xml version="1.0"?>\n'
    if header:
        if "--" in header:
            raise ValueError("an XML comment must not contain two hyphens in a row")
        lines = [f"  {line}".rstrip() for line in header.splitlines()]
        top += "\n".join(["<!--", *lines, "-->"]) + "\n"
    return top + body + "\n"


# --------------------------------------------------------------------------- checking
def _exact_file_exists(root, relative, cache):
    """True if the file exists with exactly this spelling (Linux file names are case sensitive)."""
    folder, parts = str(root), relative.split("/")
    for depth, part in enumerate(parts):
        if folder not in cache:
            with os.scandir(folder) as entries:
                cache[folder] = {entry.name: entry.is_file() for entry in entries}
        is_file = cache[folder].get(part)
        if is_file is None or is_file != (depth == len(parts) - 1):
            return False
        folder = f"{folder}/{part}"
    return True


def _check_numbers(node, where, problems):
    for name, value in node.attrib.items():
        if name not in NUMBER_ATTRIBUTES:
            continue
        count = NUMBER_ATTRIBUTES[name]
        # sensors use one number for the noise that other sensors give per axis
        allowed = {count, 1} if name in ("angle", "angular_velocity") else {count}
        try:
            numbers = [float(x) for x in value.split()]
        except ValueError:
            problems.append(f"{where}: {name}=\"{value}\" is not a number")
            continue
        if len(numbers) not in allowed:
            problems.append(f"{where}: {name}=\"{value}\" needs {count} number(s)")
        elif not all(math.isfinite(x) for x in numbers):
            problems.append(f"{where}: {name}=\"{value}\" is not finite")
        elif name in POSITIVE_ATTRIBUTES and min(numbers) <= 0.0:
            problems.append(f"{where}: {name}=\"{value}\" must be positive")


def _check_shape(node, where, problems):
    def missing(tags):
        return [t for t in tags if node.find(t) is None]

    if node.tag == "static":
        for tag in missing(("material", "look", "world_transform")):
            problems.append(f"{where}: <{tag}> is missing")
        if node.get("type") == "model" and node.find("physical/mesh") is None:
            problems.append(f"{where}: <physical><mesh> is missing")
    if node.tag in ("physical", "visual") and node.find("mesh") is not None:
        tags = [child.tag for child in node if isinstance(child.tag, str)]
        if "origin" not in tags or tags.index("origin") < tags.index("mesh"):
            problems.append(f"{where}: <origin> must follow <mesh>")
    if node.tag in ("external_part", "internal_part"):
        for tag in missing(("material", "look", "compound_transform")):
            problems.append(f"{where}: <{tag}> is missing")


def check_scenario(root, data_root):
    """List of problems in a flat scenario tree; an empty list means that it can be loaded."""
    problems, cache = [], {}
    names = {"look": {}, "material": {}, "scene": {}}

    def define(kind, name, where):
        if not name:
            problems.append(f"{where}: name is missing")
        elif name in names[kind]:
            problems.append(f"{where}: the {kind} name '{name}' is used twice")
        names[kind][name] = where

    for tag in ("environment", "materials"):
        if len(root.findall(tag)) != 1:
            problems.append(f"the scenario needs exactly one <{tag}>")
    for node in root.findall("looks/look"):
        define("look", node.get("name"), "look")
    for node in root.findall("materials/material"):
        define("material", node.get("name"), "material")
    for node in root:
        if node.tag in ("static", "robot", "dynamic", "animated", "sensor", "light", "comm"):
            define("scene", node.get("name"), node.tag)
    for robot in root.findall("robot"):
        prefix = robot.get("name")
        for node in robot:
            if node.tag in ("base_link", "link", "joint", "sensor", "actuator", "light"):
                define("scene", f"{prefix}/{node.get('name')}", node.tag)
                for part in node.findall("external_part") + node.findall("internal_part"):
                    define("scene", f"{prefix}/{node.get('name')}/{part.get('name')}", part.tag)

    def walk(node, trail):
        if not isinstance(node.tag, str):
            return
        where = trail + (f"{node.tag} '{node.get('name')}'" if node.get("name") else node.tag)
        if node.tag == "include":
            problems.append(f"{where}: the scenario must be flat, without <include>")
        for name, value in node.attrib.items():
            if "$(" in value or "${" in value:
                problems.append(f"{where}: {name}=\"{value}\" still contains a substitution")
            if name in FILE_ATTRIBUTES and "$(" not in value:
                if value.startswith(("/", "~")) or re.match(r"^[A-Za-z]:", value):
                    problems.append(f"{where}: {value} must be relative to the data directory")
                elif not _exact_file_exists(data_root, value, cache):
                    problems.append(f"{where}: file {value} does not exist")
        _check_numbers(node, where, problems)
        _check_shape(node, where, problems)
        if node.tag == "look" and not trail.endswith("looks > "):
            if node.get("name") not in names["look"]:
                problems.append(f"{where}: this look is not defined")
        if node.tag == "visual" and node.get("look") and node.get("look") not in names["look"]:
            problems.append(f"{where}: the look '{node.get('look')}' is not defined")
        if node.tag == "material" and not trail.endswith("materials > "):
            if node.get("name") not in names["material"]:
                problems.append(f"{where}: this material is not defined")
        if node.tag == "friction":
            for key in ("material1", "material2"):
                if node.get(key) not in names["material"]:
                    problems.append(f"{where}: the material '{node.get(key)}' is not defined")
        for child in node:
            walk(child, f"{where} > ")

    for node in root:
        walk(node, "")
    return problems
