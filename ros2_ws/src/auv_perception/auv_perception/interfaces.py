"""
Data exchanged between the perception modules and the node (numpy only, no ROS).

Image coordinates: x to the right, y down, the centre of the first pixel is (0.5, 0.5).
Normalised image coordinates are divided by width and height, so both run from 0 to 1.
Camera frame: x right in the image, y down, z along the view axis.
Body frame: FRD (forward, right, down), origin at the hull centre.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any

import numpy as np

BODY_FRAME = 'auv/base_link'
"""Name of the body frame."""
PIPELINE_PIXEL = 255
"""Value of a pipeline pixel in a mask, all other pixels are 0."""


def _check_array(name: str, array: Any, shape: tuple[int | None, ...]) -> np.ndarray:
    """
    Check one array of a result.

    :param shape: wanted size of every axis, None = any size.
    :raises TypeError: when it is no numpy array.
    :raises ValueError: when the shape is wrong or a number is not finite.
    """
    if not isinstance(array, np.ndarray):
        raise TypeError(f'{name} is of type {type(array).__name__}, expected a numpy array')
    fits = array.ndim == len(shape) and all(
        wanted is None or size == wanted for size, wanted in zip(array.shape, shape))
    if not fits:
        text = ' x '.join('n' if size is None else str(size) for size in shape)
        raise ValueError(f'{name} has shape {array.shape}, expected {text}')
    if not np.isfinite(array).all():
        raise ValueError(f'{name} contains NaN or infinity')
    return array


@dataclass(frozen=True)
class CameraModel:
    """Pinhole camera with optional lens distortion, as in sensor_msgs/CameraInfo."""

    width: int
    """Width of the image [px]."""
    height: int
    """Height of the image [px]."""
    fx: float
    """Focal length along x [px]."""
    fy: float
    """Focal length along y [px]."""
    cx: float
    """Place of the optical axis along x [px]."""
    cy: float
    """Place of the optical axis along y [px]."""
    distortion_model: str = ''
    """Name of the distortion model in ROS, for example plumb_bob."""
    distortion: tuple[float, ...] = ()
    """Coefficients of the distortion model; empty or all zero = no distortion."""

    @classmethod
    def from_camera_info(cls, message: Any) -> CameraModel:
        """Read a sensor_msgs/CameraInfo; raise a ValueError when it is not calibrated."""
        k = [float(value) for value in message.k]
        model = cls(int(message.width), int(message.height), k[0], k[4], k[2], k[5],
                    message.distortion_model, tuple(float(value) for value in message.d))
        numbers = (model.fx, model.fy, model.cx, model.cy, *model.distortion)
        if model.width <= 0 or model.height <= 0:
            raise ValueError(f'camera_info has the image size {model.width} x {model.height}')
        if not all(math.isfinite(value) for value in numbers) or min(model.fx, model.fy) <= 0.0:
            raise ValueError('camera_info contains no calibration (focal length is not positive)')
        return model

    @property
    def is_distorted(self) -> bool:
        """Return True when a coefficient of the distortion is not zero."""
        return any(value != 0.0 for value in self.distortion)

    def scaled(self, width: int, height: int) -> CameraModel:
        """Return the camera that belongs to the same picture resized to width x height."""
        sx, sy = width / self.width, height / self.height
        return replace(self, width=width, height=height, fx=self.fx * sx, fy=self.fy * sy,
                       cx=self.cx * sx, cy=self.cy * sy)


@dataclass(frozen=True, eq=False)
class CameraFrame:
    """One camera image after the preprocessing."""

    stamp: float
    """ROS time in the header of the camera image [s]."""
    image: np.ndarray
    """Picture, shape (height, width, 3), uint8, colour order RGB, read-only."""
    camera: CameraModel | None
    """Camera that belongs to this picture size, None before the first camera_info."""


@dataclass(frozen=True, eq=False)
class PipelineMask:
    """Pixels of one image that belong to the pipeline."""

    mask: np.ndarray
    """Shape (height, width) like the image, uint8: PIPELINE_PIXEL = pipeline, 0 = other."""
    confidence: float
    """How sure the detector is, 0 to 1."""

    def check(self) -> None:
        """Raise a ValueError when the mask cannot be published."""
        mask = _check_array('PipelineMask.mask', self.mask, (None, None))
        if mask.dtype != np.uint8:
            raise ValueError(f'PipelineMask.mask has the type {mask.dtype}, expected uint8')
        if np.any((mask != 0) & (mask != PIPELINE_PIXEL)):
            raise ValueError(f'PipelineMask.mask has values other than 0 and {PIPELINE_PIXEL}')
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f'PipelineMask.confidence = {self.confidence} is not in 0 to 1')


@dataclass(frozen=True, eq=False)
class PipelineCenterline:
    """Centre line of the pipeline in one image."""

    points: np.ndarray
    """Points (x, y) in normalised image coordinates, shape (n, 2) with n >= 2, ordered from the
    lower image border (near the vehicle) to the upper one."""

    def check(self) -> None:
        """Raise a ValueError when the line cannot be published."""
        points = _check_array('PipelineCenterline.points', self.points, (None, 2))
        if len(points) < 2:
            raise ValueError('PipelineCenterline.points needs at least two points')
        if points.min() < 0.0 or points.max() > 1.0:
            raise ValueError('PipelineCenterline.points are not normalised (0 to 1)')


@dataclass(frozen=True, eq=False)
class PipelinePose:
    """
    Place and direction of the pipeline in the body frame of the vehicle.

    The pipe frame has its x axis along the pipe in the direction of travel, y to the right and z
    away from the top of the pipe (T, N and -U of the pipe surface coordinates).
    """

    position: np.ndarray
    """Point of the pipe axis closest to the body origin (forward, right, down) [m], (3,)."""
    orientation: np.ndarray
    """Unit quaternion (x, y, z, w), pipe frame -> body frame, shape (4,)."""
    covariance: np.ndarray
    """Covariance of x, y, z [m^2] and of the rotations about x, y, z [rad^2], shape (6, 6)."""

    def check(self) -> None:
        """Raise a ValueError when the pose cannot be published."""
        _check_array('PipelinePose.position', self.position, (3,))
        orientation = _check_array('PipelinePose.orientation', self.orientation, (4,))
        _check_array('PipelinePose.covariance', self.covariance, (6, 6))
        if abs(float(np.linalg.norm(orientation)) - 1.0) > 1e-3:
            raise ValueError('PipelinePose.orientation is not a unit quaternion')


@dataclass(frozen=True, eq=False)
class InferenceResult:
    """
    Decoded output of a trained model for one image.

    An enhancement model fills `picture`, a segmentation model fills `label_image`, a detection
    model fills the three arrays with one row per object.  All coordinates belong to the picture
    that was given to the model backend.
    """

    picture: np.ndarray | None = None
    """Enhanced picture of the same size, shape (height, width, 3), uint8, RGB."""
    label_image: np.ndarray | None = None
    """Class index of every pixel, shape (height, width), uint8."""
    boxes: np.ndarray | None = None
    """Corners x_min, y_min, x_max, y_max [px], shape (n, 4)."""
    scores: np.ndarray | None = None
    """Confidence of every box, 0 to 1, shape (n,)."""
    class_ids: np.ndarray | None = None
    """Class index of every box, shape (n,)."""
    confidence: float = 0.0
    """Confidence of the result as a whole, 0 to 1."""

    def check(self) -> None:
        """Raise a ValueError when the arrays do not fit together."""
        if self.picture is not None:
            picture = _check_array('InferenceResult.picture', self.picture, (None, None, 3))
            if picture.dtype != np.uint8:
                raise ValueError(f'InferenceResult.picture is {picture.dtype}, expected uint8')
        if self.label_image is not None:
            _check_array('InferenceResult.label_image', self.label_image, (None, None))
        if self.boxes is not None:
            count = len(_check_array('InferenceResult.boxes', self.boxes, (None, 4)))
            _check_array('InferenceResult.scores', self.scores, (count,))
            _check_array('InferenceResult.class_ids', self.class_ids, (count,))
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f'InferenceResult.confidence = {self.confidence} is not in 0 to 1')


@dataclass(frozen=True)
class Defect:
    """One defect on the pipeline, an axis-parallel box in the preprocessed image."""

    class_name: str
    """`crack` or `corrosion`."""
    score: float
    """Confidence, 0 to 1."""
    center_x: float
    """Centre of the box along x [px]."""
    center_y: float
    """Centre of the box along y [px]."""
    width: float
    """Width of the box [px]."""
    height: float
    """Height of the box [px]."""
    track_id: str = ''
    """Same text for the same defect in following images, empty when it is not tracked."""


@dataclass(frozen=True)
class DefectList:
    """All defects found in one image; an empty list means "looked and found nothing"."""

    defects: tuple[Defect, ...]
    """The defects."""

    def check(self) -> None:
        """Raise an exception when an entry cannot be published."""
        for defect in self.defects:
            if not isinstance(defect, Defect):
                raise TypeError(f'DefectList contains {defect!r}, not a Defect')
            if not isinstance(defect.class_name, str) or not isinstance(defect.track_id, str):
                raise TypeError(f'{defect}: class_name and track_id must be texts')
            numbers = (defect.score, defect.center_x, defect.center_y, defect.width,
                       defect.height)
            if not all(math.isfinite(value) for value in numbers):
                raise ValueError(f'{defect} contains NaN or infinity')
            if not 0.0 <= defect.score <= 1.0 or min(defect.width, defect.height) <= 0.0:
                raise ValueError(f'{defect}: score is not in 0 to 1 or the box is empty')
