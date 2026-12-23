"""
Waypoints: loading and checking the CSV file (finished) and guidance (SKELETON).

The file has a header line and one waypoint per line, separated by commas; lines that start with
`#` are ignored:

    x,y,z,heading_deg,speed_mps,radius_m,hold_s

- x, y, z: position in the world frame NED [m], z is the depth.  Required.
- heading_deg: heading at the waypoint, 0 = north, 90 = east.  Optional, empty = free.
- speed_mps: speed on the way to the waypoint [m/s].  Optional, empty = default of the module.
- radius_m: distance at which the waypoint counts as reached [m].  Optional, empty = default.
- hold_s: time to stay there [s].  Optional, empty = 0.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable, Sequence

from auv_navigation.frames import wrap_angle
from auv_navigation.interfaces import GuidanceResult, StateEstimate
from auv_navigation.node_support import require
from auv_navigation.sensor_processing import SensorSnapshot

REQUIRED_COLUMNS = ('x', 'y', 'z')
OPTIONAL_COLUMNS = ('heading_deg', 'speed_mps', 'radius_m', 'hold_s')
MIN_SPACING = 0.05
"""Two waypoints in a row must be at least this far apart [m]."""
MAX_REPORTED_PROBLEMS = 20


@dataclass(frozen=True)
class WaypointParameters:
    """
    Settings, ROS parameters `waypoint_navigation.*`.

    Fields may be added or changed: navigation_node declares one ROS parameter for every field.
    The numbers are starting points for the simulation (assumptions), not tuned values.
    """

    enabled: bool = True
    """False = navigation_node never calls this module."""
    route_file: str = ''
    """CSV file with the waypoints, empty = no route."""
    speed: float = 0.3
    """Speed for waypoints without `speed_mps` [m/s] (assumption)."""
    radius: float = 0.5
    """Radius for waypoints without `radius_m` [m] (assumption)."""
    max_speed: float = 1.0
    """Largest speed accepted in the file [m/s] (assumption)."""
    max_depth: float = 40.0
    """Largest depth accepted in the file [m] (assumption)."""

    def __post_init__(self) -> None:
        """Refuse values that make no sense."""
        for name in ('speed', 'radius', 'max_speed', 'max_depth'):
            require(getattr(self, name) > 0.0,
                    f'parameter waypoint_navigation.{name} must be positive')


@dataclass(frozen=True)
class Waypoint:
    """One point of a route in the world frame NED."""

    x: float
    """North [m]."""
    y: float
    """East [m]."""
    z: float
    """Down = depth [m]."""
    heading: float | None
    """Heading at the waypoint [rad] in (-pi, pi], None = free."""
    speed: float
    """Speed on the way to the waypoint [m/s]."""
    radius: float
    """Distance at which the waypoint counts as reached [m]."""
    hold: float
    """Time to stay at the waypoint [s]."""


class WaypointFileError(ValueError):
    """The route cannot be used; the text lists every problem with its line number."""

    def __init__(self, source: str, problems: Sequence[str]) -> None:
        """
        Build the text.

        :param source: name of the file.
        :param problems: one text per problem.
        """
        self.problems = tuple(problems)
        shown = list(self.problems[:MAX_REPORTED_PROBLEMS])
        if len(self.problems) > len(shown):
            shown.append(f'... and {len(self.problems) - len(shown)} more')
        super().__init__(f'{source}: ' + '; '.join(shown))


def load_waypoints(path: str | Path, parameters: WaypointParameters) -> list[Waypoint]:
    """
    Read and check a route.

    :param path: CSV file in UTF-8.
    :param parameters: defaults for empty cells and limits.
    :raises WaypointFileError: when the file cannot be read or contains any mistake.
    """
    path = Path(path).expanduser()
    try:
        # utf-8-sig: spreadsheet programs like to put a byte order mark in front of the text
        with open(path, encoding='utf-8-sig', newline='') as stream:
            return parse_waypoints(stream, parameters, str(path))
    except (OSError, UnicodeDecodeError) as error:
        raise WaypointFileError(str(path), [f'cannot be read: {error}']) from error


def parse_waypoints(lines: Iterable[str], parameters: WaypointParameters,
                    source: str = 'waypoints') -> list[Waypoint]:
    """
    Convert the lines of a route file; same checks as `load_waypoints`.

    :param lines: lines of the file, the first one that is not a comment is the header.
    :param parameters: defaults for empty cells and limits.
    :param source: name used in the error text.
    """
    rows = [(number, line) for number, line in enumerate(lines, start=1)
            if line.strip() and not line.lstrip().startswith('#')]
    if not rows:
        raise WaypointFileError(source, ['the file is empty'])
    header = [name.strip() for name in next(csv.reader([rows[0][1]]))]
    problems = _check_header(header)
    if problems:
        raise WaypointFileError(source, problems)

    route: list[Waypoint] = []
    for number, line in rows[1:]:
        cells = [cell.strip() for cell in next(csv.reader([line]))]
        if len(cells) != len(header):
            problems.append(f'line {number}: {len(cells)} values, expected {len(header)}')
            continue
        waypoint, mistakes = _parse_row(dict(zip(header, cells)), parameters)
        if waypoint is not None and route:
            before = route[-1]
            distance = math.dist((waypoint.x, waypoint.y, waypoint.z),
                                 (before.x, before.y, before.z))
            if distance < MIN_SPACING:
                mistakes.append('is at the same place as the waypoint before')
        problems += [f'line {number}: {text}' for text in mistakes]
        if waypoint is not None:
            route.append(waypoint)
    if not problems and not route:
        problems.append('there is no waypoint after the header line')
    if problems:
        raise WaypointFileError(source, problems)
    return route


def _check_header(header: Sequence[str]) -> list[str]:
    """Return the mistakes in the header line."""
    if len(header) == 1 and ';' in header[0]:
        return ['use a comma between the columns and a point as decimal sign, not semicolons']
    known = REQUIRED_COLUMNS + OPTIONAL_COLUMNS
    problems = [f'column "{name}" is missing' for name in REQUIRED_COLUMNS if name not in header]
    problems += [f'unknown column "{name}", known are {", ".join(known)}'
                 for name in header if name not in known]
    problems += [f'column "{name}" appears twice' for name in known if header.count(name) > 1]
    return problems


def _parse_row(cells: dict[str, str],
               parameters: WaypointParameters) -> tuple[Waypoint | None, list[str]]:
    """Convert one line; return the waypoint (None when unusable) and the mistakes found."""
    mistakes = []
    numbers: dict[str, float | None] = {}
    for name, cell in cells.items():
        if not cell and name in OPTIONAL_COLUMNS:
            numbers[name] = None
            continue
        try:
            value = float(cell)
        except ValueError:
            value = math.nan
        if not math.isfinite(value):
            mistakes.append(f'{name} = "{cell}" is not a number')
        numbers[name] = value
    if mistakes:
        return None, mistakes

    def number(name: str, default: float) -> float:
        value = numbers.get(name)
        return default if value is None else value

    heading = numbers.get('heading_deg')
    waypoint = Waypoint(
        x=number('x', 0.0), y=number('y', 0.0), z=number('z', 0.0),
        heading=None if heading is None else wrap_angle(math.radians(heading)),
        speed=number('speed_mps', parameters.speed),
        radius=number('radius_m', parameters.radius),
        hold=number('hold_s', 0.0))
    if waypoint.z < 0.0:
        mistakes.append(f'z = {waypoint.z:g} is above the water surface (z is positive down)')
    if waypoint.z > parameters.max_depth:
        mistakes.append(f'z = {waypoint.z:g} is deeper than the limit {parameters.max_depth:g} m')
    if heading is not None and abs(heading) > 360.0:
        mistakes.append(f'heading_deg = {heading:g} is not between -360 and 360')
    if not 0.0 < waypoint.speed <= parameters.max_speed:
        mistakes.append(f'speed_mps = {waypoint.speed:g} is not in (0, {parameters.max_speed:g}]')
    if waypoint.radius <= 0.0:
        mistakes.append(f'radius_m = {waypoint.radius:g} must be positive')
    if waypoint.hold < 0.0:
        mistakes.append(f'hold_s = {waypoint.hold:g} must not be negative')
    return waypoint, mistakes


class WaypointGuidance:
    """
    Visit the waypoints of a route one after the other.

    navigation_node runs this module in the mode AUTO while the mission logic asks for
    GuidanceModule.WAYPOINT_NAVIGATION.

    TODO(student): write `start` and `update`.  A correct implementation must handle

    - the route may be empty,
    - passing a waypoint without circling around it,
    - water current that pushes the vehicle off the line between two waypoints,
    - headings that wrap at +-180 deg, and waypoints without a heading,
    - no state estimate for some time, and an estimate whose uncertainty grows,
    - limits of the commands and the time to stay at a waypoint.
    """

    def __init__(self, parameters: WaypointParameters, route: Sequence[Waypoint]) -> None:
        """
        Keep the settings and the route.

        :param parameters: settings of the guidance.
        :param route: checked waypoints from `load_waypoints`, may be empty.
        """
        self.parameters = parameters
        self.route = tuple(route)

    def start(self, now: float, estimate: StateEstimate | None) -> None:
        """
        Begin the route; called each time the module becomes active.

        :param now: ROS time [s].
        :param estimate: state of the vehicle, None when there is no estimate.
        """
        raise NotImplementedError('TODO(student): WaypointGuidance.start')

    def update(self, now: float, estimate: StateEstimate | None,
               sensors: SensorSnapshot) -> GuidanceResult:
        """
        Compute one step, called at the rate of the node (20 Hz).

        :param now: ROS time [s].
        :param estimate: state of the vehicle, None when there is no estimate.
        :param sensors: newest sensor samples, `sensors.usable(name)` tells whether one may be
            used.
        :return: RUNNING with a command (body frame, m/s and rad/s), SUCCEEDED after the last
            waypoint, FAILED when the route cannot be continued.
        """
        raise NotImplementedError('TODO(student): WaypointGuidance.update')
