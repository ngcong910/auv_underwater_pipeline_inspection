"""Folders, file formats and the camera model shared by the dataset tools.

Conventions (see the platform contract): world NED, body FRD, SI units, angles in radians unless a
name ends in ``_deg``.  The optical frame has x right in the image, y down and z along the view
axis.  The image is an ideal pinhole with square pixels: f = (width / 2) / tan(hfov / 2), principal
point (width / 2, height / 2), centre of pixel (i, j) at (i + 0.5, j + 0.5).
"""

import csv
import hashlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from . import geometry

CLASSES = ("pipeline", "crack", "corrosion")
DEFECT_CLASSES = ("crack", "corrosion")
SPLITS = ("train", "val", "test")
SAMPLE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
CAMERA_COLUMNS = ("width", "height", "hfov_deg", "x", "y", "z", "roll", "pitch", "yaw",
                  "near", "far")
POSE_COLUMNS = ("x", "y", "z", "roll", "pitch", "yaw")
VELOCITY_COLUMNS = ("u", "v", "w", "p", "q", "r")


class DatasetError(RuntimeError):
    """Wrong input or a damaged dataset; the message is meant for the user."""


def run_cli(main):
    """Run a command line tool; expected problems are printed in one line and give exit code 2."""
    try:
        return main()
    except (DatasetError, FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


# ------------------------------------------------------------------------------------ folders
class Layout:
    """File names of one dataset folder.

    ``raw/`` holds what the simulator measured (object ids, depth, capture record) and ``runs/``
    the inputs and logs of every run.  Both are needed only to rebuild annotations or metadata.
    """

    def __init__(self, root):
        self.root = Path(root)
        self.raw = self.root / "raw"
        self.runs = self.root / "runs"
        self.splits = self.root / "splits"

    def degraded(self, sample):
        """Image in difficult water."""
        return self.root / "degraded" / f"{sample}.png"

    def reference(self, sample):
        """Image of the same pose in clear water."""
        return self.root / "reference" / f"{sample}.png"

    def annotation(self, sample):
        """LabelMe file."""
        return self.root / "annotations" / f"{sample}.json"

    def mask(self, sample, name):
        """Binary mask of one class."""
        return self.root / "masks" / f"{sample}_{name}.png"

    def metadata(self, sample):
        """Metadata file."""
        return self.root / "metadata" / f"{sample}.json"

    def label_ids(self, sample):
        """Raw label pass: object id of every sub-pixel."""
        return self.raw / "labels" / f"{sample}.png"

    def depth(self, sample):
        """Raw depth image."""
        return self.raw / "depth" / f"{sample}.png"

    def record(self, sample):
        """Everything the capture run knows about a sample."""
        return self.raw / "records" / f"{sample}.json"

    def catalog(self, scene):
        """Copy of the pipeline catalogue the samples were taken from."""
        return self.runs / f"{scene}_catalog.json"

    def final_files(self, sample):
        """All files a finished sample consists of."""
        return [self.degraded(sample), self.reference(sample), self.annotation(sample),
                *(self.mask(sample, name) for name in CLASSES), self.metadata(sample)]

    def is_finished(self, sample):
        """True when every final file exists."""
        return all(path.is_file() for path in self.final_files(sample))

    def captured(self):
        """Sorted ids of the samples that have a capture record."""
        return sorted(p.stem for p in (self.raw / "records").glob("*.json"))

    def samples(self):
        """Sorted ids of all samples that own at least one final file."""
        found = set()
        for folder in ("degraded", "reference"):
            found |= {p.stem for p in (self.root / folder).glob("*.png")}
        for folder in ("annotations", "metadata"):
            found |= {p.stem for p in (self.root / folder).glob("*.json")}
        for path in (self.root / "masks").glob("*.png"):
            found.add(path.stem.rpartition("_")[0])
        return sorted(found)


def default_dataset_dir():
    """Dataset folder inside the repository (its contents are ignored by git)."""
    from . import paths
    return paths.simulation_root() / "dataset"


def check_sample_id(sample):
    """Return the id, or raise when it cannot be used as a file name."""
    if not SAMPLE_ID.match(str(sample)):
        raise DatasetError(f"'{sample}' is not a valid sample id (letters, digits, '-' and '_')")
    return str(sample)


# ------------------------------------------------------------------------------------ files
def _replace(path, write):
    """Create a file completely or not at all."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        write(part)
        os.replace(part, path)
    finally:
        if part.exists():
            part.unlink()
    return path


def write_json(path, data, indent=1):
    """Write ASCII JSON with LF line ends (LabelMe opens files with the encoding of the system)."""
    text = json.dumps(data, indent=indent, ensure_ascii=True, allow_nan=False) + "\n"
    return _replace(path, lambda part: part.write_bytes(text.encode("ascii")))


def read_json(path):
    """Read a JSON file; a broken file gives a DatasetError with its name."""
    try:
        with open(path, encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, ValueError) as error:
        raise DatasetError(f"cannot read {path}: {error}") from error


def write_csv(path, header, rows):
    """Write a CSV file with LF line ends."""
    def write(part):
        with open(part, "w", encoding="utf-8", newline="") as stream:
            table = csv.writer(stream, lineterminator="\n")
            table.writerow(header)
            table.writerows(rows)
    return _replace(path, write)


def read_csv(path, required=()):
    """Read a CSV file as a list of dictionaries; lines that start with # are comments."""
    try:
        with open(path, encoding="utf-8-sig", newline="") as stream:
            lines = [line for line in stream if line.strip() and not line.startswith("#")]
    except OSError as error:
        raise DatasetError(f"cannot read {path}: {error}") from error
    table = csv.DictReader(lines, skipinitialspace=True)
    header = [name.strip() for name in table.fieldnames or []]
    missing = [name for name in required if name not in header]
    if missing:
        raise DatasetError(f"{path}: missing column(s) {', '.join(missing)}")
    table.fieldnames = header
    return [{k: (v or "").strip() for k, v in row.items() if k is not None} for row in table]


def write_png(path, array, level=6):
    """Write an 8-bit PNG, (h, w) grey or (h, w, 3) RGB."""
    array = np.asarray(array)
    if array.dtype != np.uint8:
        raise DatasetError(f"{path}: only 8-bit images are written, got {array.dtype}")
    image = Image.fromarray(array)
    return _replace(path, lambda part: image.save(part, format="PNG", compress_level=level))


def read_png(path, mode=None):
    """Read an image as an array; `mode` ("RGB", "L") is the mode the file must already have."""
    try:
        with Image.open(path) as image:
            if mode and image.mode != mode:
                raise DatasetError(f"{path}: image mode is {image.mode}, expected {mode}")
            return np.array(image)
    except OSError as error:
        raise DatasetError(f"cannot read {path}: {error}") from error


def sha256(path):
    """Hexadecimal SHA-256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rounded(value, digits=6):
    """Plain Python numbers rounded for JSON; works on nested lists and arrays, nan becomes null."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v, digits) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), digits) + 0.0 if math.isfinite(value) else None
    return value


# ------------------------------------------------------------------------------------ colour
def srgb_to_linear(image):
    """8-bit sRGB to linear light, 0..1, float32."""
    return _LINEAR[np.asarray(image, dtype=np.uint8)]


def linear_to_srgb(light):
    """Linear light 0..1 to 8-bit sRGB."""
    light = np.clip(np.asarray(light, dtype=np.float32), 0.0, 1.0)
    code = np.where(light <= 0.0031308, 12.92 * light,
                    1.055 * np.power(np.maximum(light, 1e-9), 1.0 / 2.4) - 0.055)
    return np.rint(code * 255.0).astype(np.uint8)


def _linear_table():
    code = np.arange(256, dtype=np.float64) / 255.0
    return np.where(code <= 0.04045, code / 12.92, ((code + 0.055) / 1.055) ** 2.4).astype(np.float32)


_LINEAR = _linear_table()


def srgb_to_lab(image):
    """8-bit sRGB (..., 3) to CIE L*a*b* (D65); float32, L 0..100."""
    rgb = srgb_to_linear(image)
    matrix = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]], dtype=np.float32)
    xyz = rgb @ (matrix / matrix.sum(1, keepdims=True)).T
    f = np.where(xyz > 0.008856452, np.cbrt(xyz), xyz * 7.787037 + 16.0 / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]),
                     200.0 * (f[..., 1] - f[..., 2])], axis=-1).astype(np.float32)


def luminance(image):
    """Relative luminance (linear, 0..1) of an 8-bit sRGB image."""
    return srgb_to_linear(image) @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def downsample_linear(image, factor):
    """Average factor x factor blocks in linear light; input and output are 8-bit sRGB."""
    if factor == 1:
        return np.asarray(image)
    height, width = image.shape[:2]
    if height % factor or width % factor:
        raise DatasetError(f"an image of {width} x {height} cannot be reduced by {factor}")
    light = srgb_to_linear(image)
    blocks = light.reshape(height // factor, factor, width // factor, factor, -1)
    return linear_to_srgb(blocks.mean(axis=(1, 3)))


# ------------------------------------------------------------------------------------ camera
@dataclass(frozen=True)
class Camera:
    """Pinhole camera and its mount: pose of the optical frame in the body frame (m, rad)."""

    width: int
    height: int
    hfov_deg: float
    position: tuple = (0.0, 0.0, 0.0)
    rpy: tuple = (0.0, 0.0, 0.0)
    near: float = 0.02
    far: float = 1000.0

    @property
    def focal(self):
        """Focal length in pixels."""
        return 0.5 * self.width / math.tan(0.5 * math.radians(self.hfov_deg))

    @property
    def matrix(self):
        """3 x 3 intrinsic matrix."""
        return np.array([[self.focal, 0.0, 0.5 * self.width],
                         [0.0, self.focal, 0.5 * self.height], [0.0, 0.0, 1.0]])

    def world_pose(self, xyz, rpy):
        """Camera centre and camera-to-world rotation for a body pose (NED, rad)."""
        body = geometry.rpy_to_matrix(*rpy)
        centre = np.asarray(xyz, dtype=float) + body @ np.asarray(self.position, dtype=float)
        return centre, body @ geometry.rpy_to_matrix(*self.rpy)

    def body_position(self, centre, rpy):
        """Body position that puts the camera centre at `centre` for the body attitude `rpy`."""
        body = geometry.rpy_to_matrix(*rpy)
        return np.asarray(centre, dtype=float) - body @ np.asarray(self.position, dtype=float)

    def project(self, points, centre, rotation):
        """Image coordinates (u, v) in pixels and depth z (m) along the view axis of N x 3 points."""
        local = (np.asarray(points, dtype=float) - centre) @ rotation
        z = local[:, 2]
        safe = np.where(np.abs(z) > 1e-9, z, 1e-9)
        return (0.5 * self.width + self.focal * local[:, 0] / safe,
                0.5 * self.height + self.focal * local[:, 1] / safe, z)

    def inside(self, u, v, z, margin=0.0):
        """True for points in front of the camera whose image lies `margin` pixels inside."""
        return ((z > self.near) & (u >= margin) & (u < self.width - margin)
                & (v >= margin) & (v < self.height - margin))

    def directions(self, u, v):
        """Unit view directions (N x 3) in the optical frame for image coordinates in pixels."""
        u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        rays = np.stack([(u - 0.5 * self.width) / self.focal, (v - 0.5 * self.height) / self.focal,
                         np.ones_like(u)], axis=-1)
        return rays / np.linalg.norm(rays, axis=-1, keepdims=True)

    def unproject(self, u, v, z, centre, rotation):
        """World points of image coordinates with their depth along the view axis."""
        u, v, z = (np.asarray(a, dtype=float) for a in (u, v, z))
        local = np.stack([(u - 0.5 * self.width) / self.focal * z,
                          (v - 0.5 * self.height) / self.focal * z, z], axis=-1)
        return local @ np.asarray(rotation).T + centre

    def row(self):
        """Values in the order of CAMERA_COLUMNS."""
        return [self.width, self.height, self.hfov_deg, *self.position, *self.rpy, self.near, self.far]

    @classmethod
    def read(cls, path):
        """Read the one-row file ``rig/camera.csv``."""
        rows = read_csv(path, CAMERA_COLUMNS)
        if len(rows) != 1:
            raise DatasetError(f"{path}: exactly one camera row is needed")
        value = {name: float(rows[0][name]) for name in CAMERA_COLUMNS}
        return cls(int(value["width"]), int(value["height"]), value["hfov_deg"],
                   (value["x"], value["y"], value["z"]),
                   (value["roll"], value["pitch"], value["yaw"]), value["near"], value["far"])

    def as_dict(self):
        """JSON form used in plans and capture records."""
        return dict(zip(CAMERA_COLUMNS, self.row()))

    @classmethod
    def from_dict(cls, data):
        """Inverse of `as_dict`."""
        return cls(int(data["width"]), int(data["height"]), float(data["hfov_deg"]),
                   tuple(float(data[k]) for k in ("x", "y", "z")),
                   tuple(float(data[k]) for k in ("roll", "pitch", "yaw")),
                   float(data["near"]), float(data["far"]))


# ------------------------------------------------------------------------------------ depth
def decode_depth(image):
    """Depth in metres from the packed RGB image of the capture tool (0.1 mm units, 0 = none)."""
    rgb = np.asarray(image).astype(np.int64)
    return ((rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]).astype(np.float64) * 1e-4


def encode_depth(depth):
    """Inverse of `decode_depth`; values outside the 24-bit range become 0."""
    units = np.rint(np.nan_to_num(np.asarray(depth, dtype=np.float64), posinf=0.0) * 1e4)
    units = np.where((units > 0) & (units < (1 << 24)), units, 0).astype(np.int64)
    return np.stack([units >> 16 & 255, units >> 8 & 255, units & 255], axis=-1).astype(np.uint8)


def decode_ids(image):
    """Object ids from the label pass of the capture tool (red = high byte, green = low byte)."""
    rgb = np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise DatasetError("the label pass must be an RGB image")
    return rgb[..., 0].astype(np.uint16) << 8 | rgb[..., 1]


def encode_ids(ids):
    """Inverse of `decode_ids`."""
    ids = np.asarray(ids).astype(np.uint16)
    return np.stack([ids >> 8, ids & 255, np.zeros_like(ids)], axis=-1).astype(np.uint8)
