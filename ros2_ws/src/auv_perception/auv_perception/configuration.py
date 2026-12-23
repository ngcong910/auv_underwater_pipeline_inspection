"""
Parameters of perception_node and dataset_recorder: one dataclass per group of perception.yaml.

A new field in one of the dataclasses is automatically a new ROS parameter `<group>.<field>`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from auv_perception.classical_vision import ClassicalVisionParameters
from auv_perception.defect_processing import DefectProcessingParameters
from auv_perception.image_preprocessing import PreprocessingParameters
from auv_perception.inference import InferenceParameters
from auv_perception.node_support import require
from auv_perception.pipeline_geometry import PipelineGeometryParameters
from auv_perception.pose_log import SPACING_DISTANCE, SPACING_MODES

SOURCE_NONE = 'none'
SOURCE_CLASSICAL = 'classical'
SOURCE_MODEL = 'model'
MASK_SOURCES = (SOURCE_NONE, SOURCE_CLASSICAL, SOURCE_MODEL)

RELIABLE = 'reliable'
BEST_EFFORT = 'best_effort'


@dataclass(frozen=True)
class NodeParameters:
    """Settings of perception_node itself."""

    mask_source: str = SOURCE_CLASSICAL
    """Who finds the pipeline: `classical` (classical_vision.py), `model` (a trained network) or
    `none`.  The status topic always shows which one is in use."""
    max_rate_hz: float = 0.0
    """Largest number of images processed per second, 0 = every image of the camera."""
    status_rate_hz: float = 1.0
    """Rate of the status topic [Hz]."""

    def __post_init__(self) -> None:
        """Refuse settings that cannot work."""
        require(self.mask_source in MASK_SOURCES,
                f'parameter mask_source must be one of {", ".join(MASK_SOURCES)}')
        require(self.max_rate_hz >= 0.0, 'parameter max_rate_hz must not be negative')
        require(0.1 <= self.status_rate_hz <= 50.0,
                'parameter status_rate_hz must be between 0.1 and 50')


@dataclass(frozen=True)
class CameraParameters:
    """Settings for receiving the camera, ROS parameters `camera.*`, used by both nodes."""

    reliability: str = RELIABLE
    """`reliable` for the simulator: large images arrive complete.  Many drivers of real cameras
    send `best_effort`; a reliable receiver gets nothing from them."""
    timeout_s: float = 1.0
    """Age at which the camera counts as silent [s]."""

    def __post_init__(self) -> None:
        """Refuse settings that cannot work."""
        require(self.reliability in (RELIABLE, BEST_EFFORT),
                f'parameter camera.reliability must be {RELIABLE} or {BEST_EFFORT}')
        require(self.timeout_s > 0.0, 'parameter camera.timeout_s must be positive')


@dataclass(frozen=True)
class RecorderParameters:
    """Settings of dataset_recorder, ROS parameters `recorder.*`."""

    output_dir: str = ''
    """Folder for all sessions; empty = `auv_recordings` in the home folder."""
    session: str = ''
    """Name of the session; empty = `live_` and the time of the start."""
    spacing: str = SPACING_DISTANCE
    """Continuous recording: one sample per `distance` travelled or per `time`."""
    distance_m: float = 0.25
    """Travelled way between two samples [m]."""
    interval_s: float = 1.0
    """Time between two samples [s]."""
    save_images: bool = True
    """Save the live camera image of every sample as a preview."""
    image_format: str = 'jpg'
    """Format of the preview, `jpg` or `png`."""
    jpeg_quality: int = 90
    """Quality of the preview as jpg, 1 to 100."""
    pose_timeout_s: float = 0.5
    """No sample is saved when the last vehicle pose is older than this [s]."""
    min_free_space_mb: float = 1000.0
    """Recording stops when the disk has less free space than this [MB]."""
    scenario: str = ''
    """Name of the scenario, only written to the files (the launch file fills it in)."""
    deployment: str = ''
    """Name of the deployment profile, only written to the files."""
    water: str = ''
    """Name of the water profile, only written to the files."""
    lighting: str = ''
    """Name of the lighting profile, only written to the files."""
    current: str = ''
    """Name of the current profile, only written to the files."""

    def __post_init__(self) -> None:
        """Refuse settings that cannot work."""
        require(self.spacing in SPACING_MODES,
                f'parameter recorder.spacing must be one of {", ".join(SPACING_MODES)}')
        require(self.distance_m > 0.0, 'parameter recorder.distance_m must be positive')
        require(self.interval_s > 0.0, 'parameter recorder.interval_s must be positive')
        require(self.image_format in ('jpg', 'png'),
                'parameter recorder.image_format must be jpg or png')
        require(1 <= self.jpeg_quality <= 100,
                'parameter recorder.jpeg_quality must be between 1 and 100')
        require(self.pose_timeout_s > 0.0, 'parameter recorder.pose_timeout_s must be positive')


PERCEPTION_GROUPS: Mapping[str, type] = {
    '': NodeParameters,
    'camera': CameraParameters,
    'preprocessing': PreprocessingParameters,
    'classical_vision': ClassicalVisionParameters,
    'inference': InferenceParameters,
    'pipeline_geometry': PipelineGeometryParameters,
    'defect_processing': DefectProcessingParameters,
}
"""Groups read by perception_node -> dataclass."""

RECORDER_GROUPS: Mapping[str, type] = {
    'camera': CameraParameters,
    'recorder': RecorderParameters,
}
"""Groups read by dataset_recorder -> dataclass."""
