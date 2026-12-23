"""
Files and spacing rule of the dataset recorder (complete, no ROS).

A recording session is one folder:

- `poses.csv`    one line per sample, exactly the columns POSE_COLUMNS.  The survey planner reads
                 this file (`plan_survey.py --pose-log`) so that the capture tool can take the
                 real, paired dataset images at the same poses later,
- `samples.csv`  further data of the same samples: trigger, image file, camera frame, conditions,
- `session.yaml` settings of the session,
- `preview/`     the live camera image of every sample.  It only shows what the pose looks like;
                 it is not a dataset image.

Pose: origin of the body frame in the world frame NED [m], roll pitch yaw [rad] with
R = Rz(yaw) * Ry(pitch) * Rx(roll).  Velocities u, v, w [m/s] and p, q, r [rad/s] in the body
frame FRD.  `stamp` is the ROS time of the pose in seconds.
"""

from __future__ import annotations

from collections import deque
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

import yaml

POSE_COLUMNS = ('sample_id', 'x', 'y', 'z', 'roll', 'pitch', 'yaw', 'u', 'v', 'w', 'p', 'q', 'r',
                'stamp')
SAMPLE_COLUMNS = ('sample_id', 'trigger', 'image_file', 'camera_frame', 'image_stamp',
                  'pose_minus_image_s', 'travelled_m', 'scenario', 'deployment', 'water',
                  'lighting', 'current')
POSE_FILE = 'poses.csv'
SAMPLE_FILE = 'samples.csv'
SESSION_FILE = 'session.yaml'
PREVIEW_FOLDER = 'preview'

SPACING_TIME = 'time'
SPACING_DISTANCE = 'distance'
SPACING_MODES = (SPACING_TIME, SPACING_DISTANCE)

JUMP = 1.0
"""A longer way between two neighbouring poses [m] is a reset of the vehicle, not a motion."""
IMAGE_JITTER = 0.025
"""An image may arrive this much too early [s]: the simulator draws in steps of 1/60 s."""


@dataclass(frozen=True)
class VehiclePose:
    """True pose and velocity of the vehicle at one moment."""

    seconds: int
    """ROS time, whole seconds."""
    nanoseconds: int
    """ROS time, rest in nanoseconds."""
    position: tuple[float, float, float]
    """x, y, z in the world frame NED [m]."""
    angles: tuple[float, float, float]
    """Roll, pitch, yaw [rad]."""
    linear: tuple[float, float, float]
    """u, v, w in the body frame [m/s]."""
    angular: tuple[float, float, float]
    """p, q, r in the body frame [rad/s]."""

    @property
    def stamp(self) -> float:
        """Return the ROS time in seconds."""
        return self.seconds + 1e-9 * self.nanoseconds

    def row(self, sample_id: str) -> list[str]:
        """Return the line for `poses.csv`; the stamp keeps all its digits."""
        numbers = (*self.position, *self.angles, *self.linear, *self.angular)
        return [sample_id, *(f'{value + 0.0:.9g}' for value in numbers),
                f'{self.seconds}.{self.nanoseconds:09d}']


def pose_from_odometry(message: Any) -> VehiclePose:
    """
    Convert a nav_msgs/Odometry with the pose in the world and velocities in the body frame.

    :raises ValueError: when a number is not finite or the quaternion is not a rotation.
    """
    position, turn = message.pose.pose.position, message.pose.pose.orientation
    linear, angular = message.twist.twist.linear, message.twist.twist.angular
    numbers = [float(value) for value in (
        position.x, position.y, position.z, turn.x, turn.y, turn.z, turn.w, linear.x, linear.y,
        linear.z, angular.x, angular.y, angular.z)]
    if not all(math.isfinite(value) for value in numbers):
        raise ValueError('the vehicle pose contains NaN or infinity')
    length = math.sqrt(sum(value * value for value in numbers[3:7]))
    if abs(length - 1.0) > 0.05:
        raise ValueError('the orientation of the vehicle is not a unit quaternion')
    x, y, z, w = (value / length for value in numbers[3:7])
    angles = (math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)),
              math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x)))),
              math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
    stamp = message.header.stamp
    return VehiclePose(int(stamp.sec), int(stamp.nanosec), tuple(numbers[:3]), angles,
                       tuple(numbers[7:10]), tuple(numbers[10:]))


class PoseBuffer:
    """Remember the poses of the last seconds and find the one that belongs to an image."""

    def __init__(self, duration: float = 2.0) -> None:
        """
        Start empty.

        :param duration: how long a pose is kept [s].
        """
        self.duration = duration
        self._poses: deque[VehiclePose] = deque()

    @property
    def newest(self) -> VehiclePose | None:
        """Return the last pose, None before the first one."""
        return self._poses[-1] if self._poses else None

    def add(self, pose: VehiclePose) -> None:
        """Add a pose; a clock that jumped back empties the buffer first."""
        if self._poses and pose.stamp < self._poses[-1].stamp:
            self._poses.clear()
        self._poses.append(pose)
        while self._poses[0].stamp < pose.stamp - self.duration:
            self._poses.popleft()

    def nearest(self, stamp: float) -> VehiclePose | None:
        """Return the pose whose time is closest to the stamp [s]."""
        if not self._poses:
            return None
        return min(self._poses, key=lambda pose: abs(pose.stamp - stamp))


class SpacingRule:
    """
    Tell when the next sample of a continuous recording is due.

    Samples follow a fixed raster of time or of travelled way.  A sample that comes a little late
    does not delay the ones after it, so the mean spacing is the wanted one.
    """

    def __init__(self, mode: str, interval: float, distance: float) -> None:
        """
        Start with the first sample due at once.

        :param mode: SPACING_TIME or SPACING_DISTANCE.
        :param interval: time between two samples [s].
        :param distance: travelled way between two samples [m].
        """
        if mode not in SPACING_MODES:
            raise ValueError(f'spacing "{mode}" is not one of {", ".join(SPACING_MODES)}')
        self.mode = mode
        self.step = interval if mode == SPACING_TIME else distance
        if not (math.isfinite(self.step) and self.step > 0.0):
            raise ValueError(f'the spacing by {mode} must be a positive number')
        # with an interval equal to the image period, an early image must not cost a whole step
        self._early = min(0.25 * self.step, IMAGE_JITTER) if mode == SPACING_TIME else 1e-9
        self.travelled = 0.0
        self._position: tuple[float, float, float] | None = None
        self._next: float | None = None

    def move(self, position: tuple[float, float, float]) -> None:
        """Add the way from the previous position to this one [m]."""
        if self._position is not None:
            way = math.dist(self._position, position)
            if way < JUMP:
                self.travelled += way
        self._position = position

    def restart(self) -> None:
        """Make the next sample due at once; called when a recording begins."""
        self._next = None

    def due(self, stamp: float) -> bool:
        """
        Return True when a sample should be taken now.

        :param stamp: time [s]; not used when the spacing is a distance.
        """
        if self._next is None:
            return True
        value = stamp if self.mode == SPACING_TIME else self.travelled
        # the second condition: the clock was set back
        return value >= self._next - self._early or value < self._next - 2.0 * self.step

    def taken(self, stamp: float) -> None:
        """Plan the next sample after one has been taken at this time [s]."""
        value = stamp if self.mode == SPACING_TIME else self.travelled
        planned = value if self._next is None else self._next
        following = planned + self.step
        if not value < following <= value + self.step + 2.0 * self._early:
            following = value + self.step  # far behind the raster: start a new one
        self._next = following


class PoseLog:
    """
    Write the files of one session.

    The folder is created with the first sample.  An existing session is continued with the next
    number, so a restarted node with the same session name does not overwrite anything.
    """

    def __init__(self, folder: Path, session: str, about: Mapping[str, Any]) -> None:
        """
        Look for an earlier part of the same session.

        :param folder: folder of the session.
        :param session: first part of every sample id: letters, digits, `_` and `-`.
        :param about: settings that are written to `session.yaml`.
        :raises ValueError: when the name or an existing file does not fit.
        """
        if not re.fullmatch(r'[A-Za-z0-9_-]+', session):
            raise ValueError(f'session name "{session}" may only contain letters, digits, _ and -')
        self.folder = Path(folder)
        self.session = session
        self._about = dict(about)
        self._count = self._existing_samples()

    @property
    def count(self) -> int:
        """Return the number of the last sample."""
        return self._count

    def _existing_samples(self) -> int:
        """Return the highest number in an existing pose file."""
        path = self.folder / POSE_FILE
        if not path.exists():
            return 0
        text = path.read_text(encoding='utf-8')
        if not text.endswith('\n'):
            raise ValueError(f'{path} ends in the middle of a line: repair it or choose another '
                             'session name')
        rows = list(csv.reader(text.splitlines()))
        if tuple(rows[0]) != POSE_COLUMNS:
            raise ValueError(f'{path} has other columns: choose another session name')
        prefix = f'{self.session}_'
        numbers = [int(row[0][len(prefix):]) for row in rows[1:]
                   if row and row[0].startswith(prefix) and row[0][len(prefix):].isdigit()]
        return max(numbers, default=0)

    def append(self, pose: VehiclePose, details: Mapping[str, Any], picture: bytes | None = None,
               ending: str = 'jpg') -> str:
        """
        Save one sample.

        :param pose: pose and velocity of the vehicle.
        :param details: values for the columns of `samples.csv`; missing ones stay empty.
        :param picture: encoded preview image, None when there is no image.
        :param ending: ending of the preview file.
        :return: the sample id.
        :raises OSError: when a file cannot be written.
        """
        number = self._count + 1
        sample_id = f'{self.session}_{number:06d}'
        self._prepare()
        image_file = ''
        if picture is not None:  # first the image: a line never points to a missing file
            image_file = f'{PREVIEW_FOLDER}/{sample_id}.{ending}'
            (self.folder / image_file).write_bytes(picture)
        values = {**details, 'sample_id': sample_id, 'image_file': image_file}
        unknown = set(values) - set(SAMPLE_COLUMNS)
        if unknown:
            raise ValueError(f'unknown columns {sorted(unknown)}')
        self._write(SAMPLE_FILE, [values.get(name, '') for name in SAMPLE_COLUMNS])
        self._write(POSE_FILE, pose.row(sample_id))
        self._count = number
        return sample_id

    def _prepare(self) -> None:
        """Create the folders and files that are not there yet, with their header lines."""
        (self.folder / PREVIEW_FOLDER).mkdir(parents=True, exist_ok=True)
        about = self.folder / SESSION_FILE
        if not about.exists():
            with open(about, 'w', encoding='utf-8', newline='\n') as stream:
                yaml.safe_dump(self._about, stream, sort_keys=False, allow_unicode=True)
        for name, columns in ((SAMPLE_FILE, SAMPLE_COLUMNS), (POSE_FILE, POSE_COLUMNS)):
            if not (self.folder / name).exists():
                self._write(name, columns)

    def _write(self, name: str, row: Iterable[Any]) -> None:
        """Append one line and close the file, so that a crash later loses nothing."""
        with open(self.folder / name, 'a', encoding='utf-8', newline='') as stream:
            csv.writer(stream, lineterminator='\n').writerow(row)
