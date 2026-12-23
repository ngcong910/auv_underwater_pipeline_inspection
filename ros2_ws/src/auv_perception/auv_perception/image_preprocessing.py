"""
Preparation of the camera image (complete): conversion, removal of lens distortion, new size.

There is no enhancement here (no white balance, contrast, haze or noise treatment): every module
gets the picture as the camera delivered it.  Colour order is RGB everywhere; only OpenCV
functions that read or write files expect BGR.
"""

from __future__ import annotations

import array
from dataclasses import dataclass, replace
from typing import Any, Callable

from auv_perception.interfaces import CameraFrame, CameraModel
from auv_perception.node_support import require, stamp_to_seconds
import cv2
import numpy as np

UndistortFunction = Callable[[np.ndarray], np.ndarray]
"""Takes and returns a picture of the size of the camera."""

ENCODINGS = {
    'rgb8': (3, (0, 1, 2)),
    'bgr8': (3, (2, 1, 0)),
    'rgba8': (4, (0, 1, 2)),
    'bgra8': (4, (2, 1, 0)),
    'mono8': (1, (0, 0, 0)),
    '8UC1': (1, (0, 0, 0)),
}
"""Encoding in sensor_msgs/Image -> number of channels, positions of R, G and B."""
OPENCV_DISTORTION_MODELS = ('plumb_bob', 'rational_polynomial')


class ImageFormatError(ValueError):
    """The image message cannot be read."""


@dataclass(frozen=True)
class PreprocessingParameters:
    """Settings, ROS parameters `preprocessing.*`."""

    output_width: int = 600
    """Width of the picture for all following steps [px], 0 = size of the camera."""
    output_height: int = 0
    """Height of the picture [px], 0 = keep the ratio of width and height."""
    undistort: bool = False
    """Remove the lens distortion given in camera_info.  The simulated camera has none."""

    def __post_init__(self) -> None:
        """Refuse sizes that cannot work."""
        require(self.output_width >= 0 and self.output_height >= 0,
                'parameters preprocessing.output_width and output_height must not be negative')
        require(self.output_width > 0 or self.output_height == 0,
                'parameter preprocessing.output_height needs preprocessing.output_width')


def image_from_message(message: Any) -> np.ndarray:
    """
    Convert a sensor_msgs/Image with 8 bits per channel to an RGB picture.

    :param message: image message; rows may be longer than the picture (`step`).
    :return: shape (height, width, 3), uint8, colour order RGB.
    """
    if message.encoding not in ENCODINGS:
        raise ImageFormatError(f'encoding "{message.encoding}" is not supported, '
                               f'known are {", ".join(ENCODINGS)}')
    channels, order = ENCODINGS[message.encoding]
    height, width, step = int(message.height), int(message.width), int(message.step)
    data = np.frombuffer(message.data, dtype=np.uint8)
    if height <= 0 or width <= 0 or step < width * channels or data.size < step * height:
        raise ImageFormatError(
            f'{data.size} bytes do not fit {width} x {height} {message.encoding}, step {step}')
    rows = data[:step * height].reshape(height, step)[:, :width * channels]
    picture = rows.reshape(height, width, channels)
    if order == (0, 1, 2) and channels == 3:
        return picture.copy()
    return picture[:, :, list(order)]  # selecting with a list makes a copy


def image_to_message(picture: np.ndarray, encoding: str, header: Any, message_type: type) -> Any:
    """
    Convert a picture to a sensor_msgs/Image.

    :param picture: uint8, shape (height, width, 3) for `rgb8` or (height, width) for `mono8`.
    :param encoding: `rgb8` or `mono8`.
    :param header: header of the camera image; time and frame of the result are the same.
    :param message_type: the class sensor_msgs.msg.Image.
    """
    shape = {'rgb8': (3, 3), 'mono8': (2, None)}[encoding]
    if picture.dtype != np.uint8 or picture.ndim != shape[0] or (
            picture.ndim == 3 and picture.shape[2] != shape[1]):
        raise ImageFormatError(f'{picture.dtype} {picture.shape} is not a {encoding} picture')
    message = message_type()
    message.header.stamp = header.stamp
    message.header.frame_id = header.frame_id
    message.height, message.width = int(picture.shape[0]), int(picture.shape[1])
    message.encoding = encoding
    message.is_bigendian = 0
    message.step = message.width * (3 if picture.ndim == 3 else 1)
    # an array.array is taken over as it is; a list or bytes would be checked byte by byte
    message.data = array.array('B', picture.tobytes())
    return message


def encode_picture(picture: np.ndarray, ending: str, jpeg_quality: int = 90) -> bytes:
    """
    Compress a picture for a file.

    :param picture: RGB, uint8, shape (height, width, 3).
    :param ending: `jpg` (small) or `png` (lossless).
    :param jpeg_quality: 1 to 100, only used for `jpg`.
    """
    options = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if ending == 'jpg' else []
    done, data = cv2.imencode(f'.{ending}', cv2.cvtColor(picture, cv2.COLOR_RGB2BGR), options)
    if not done:
        raise ImageFormatError(f'the picture cannot be written as {ending}')
    return data.tobytes()


def make_undistort(camera: CameraModel) -> UndistortFunction:
    """
    Build the function that removes the lens distortion of a calibrated camera.

    The result has the same size and the same camera matrix.  Calibration tools count pixel
    centres from 0, this package from 0.5; the difference of half a pixel is ignored here.

    :param camera: calibration with the model plumb_bob or rational_polynomial.
    """
    if camera.distortion_model not in OPENCV_DISTORTION_MODELS:
        raise ValueError(f'distortion model "{camera.distortion_model}" is not supported, '
                         f'known are {", ".join(OPENCV_DISTORTION_MODELS)}')
    matrix = np.array([[camera.fx, 0.0, camera.cx], [0.0, camera.fy, camera.cy], [0.0, 0.0, 1.0]])
    map_x, map_y = cv2.initUndistortRectifyMap(
        matrix, np.array(camera.distortion), None, matrix, (camera.width, camera.height),
        cv2.CV_32FC1)

    def undistort(picture: np.ndarray) -> np.ndarray:
        return cv2.remap(picture, map_x, map_y, cv2.INTER_LINEAR)

    return undistort


class ImagePreprocessor:
    """Turn camera messages into pictures of one size, together with the matching camera."""

    def __init__(self, parameters: PreprocessingParameters,
                 undistort: UndistortFunction | None = None) -> None:
        """
        Keep the settings.

        :param parameters: size of the result and switch for the lens distortion.
        :param undistort: own function that is used instead of the one built from camera_info;
            it is always applied, for example for a camera behind a flat window.
        """
        self.parameters = parameters
        self._own_undistort = undistort
        self._undistort = undistort
        self._camera: CameraModel | None = None

    @property
    def camera(self) -> CameraModel | None:
        """Return the camera from the last camera_info, None before the first one."""
        return self._camera

    def set_camera(self, camera: CameraModel) -> None:
        """
        Take the calibration; does nothing when it is the same as before.

        :raises ValueError: when the distortion model is not supported.
        """
        if camera == self._camera:
            return
        self._camera = camera
        if self._own_undistort is None:
            self._undistort = None
            if self.parameters.undistort and camera.is_distorted:
                self._undistort = make_undistort(camera)

    def output_size(self, width: int, height: int) -> tuple[int, int]:
        """Return width and height of the result for a camera picture of this size."""
        wanted = self.parameters.output_width
        if wanted == 0:
            return width, height
        if self.parameters.output_height > 0:
            return wanted, self.parameters.output_height
        return wanted, max(1, round(height * wanted / width))

    def process(self, message: Any) -> CameraFrame:
        """
        Prepare one image.

        :param message: sensor_msgs/Image from the camera.
        :return: picture and camera of the new size.  The camera is None as long as there was no
            camera_info, or when its size does not fit the image.
        :raises ImageFormatError: when the message cannot be read.
        """
        picture = image_from_message(message)
        height, width = picture.shape[:2]
        camera = self._camera
        if camera is not None and (camera.width, camera.height) != (width, height):
            camera = None
        if self._undistort is not None and (camera is not None or self._own_undistort is not None):
            picture = self._undistort(picture)
            if camera is not None:
                camera = replace(camera, distortion_model='', distortion=())
        size = self.output_size(width, height)
        if size != (width, height):
            # INTER_AREA averages all pixels when the picture gets smaller
            method = cv2.INTER_AREA if size[0] < width else cv2.INTER_LINEAR
            picture = cv2.resize(picture, size, interpolation=method)
            camera = None if camera is None else camera.scaled(*size)
        picture.setflags(write=False)
        return CameraFrame(stamp_to_seconds(message.header.stamp), picture, camera)
