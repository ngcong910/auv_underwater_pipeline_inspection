"""
Detection of the pipeline with classical image processing: SKELETON, to be written by the student.

perception_node calls the detector for every image when `mask_source` is `classical` and publishes
the result as /auv/perception/pipeline_mask.
"""

from __future__ import annotations

from dataclasses import dataclass

from auv_perception.interfaces import CameraFrame, PipelineMask


@dataclass(frozen=True)
class ClassicalVisionParameters:
    """
    Settings, ROS parameters `classical_vision.*`.

    Fields may be added or changed: perception_node declares one ROS parameter for every field.
    """

    enabled: bool = True
    """False = perception_node never calls the detector."""
    min_area: float = 0.02
    """Smallest part of the picture that may count as pipeline, 0 to 1 (assumption)."""


class ClassicalPipelineDetector:
    """
    Find the pixels of the pipeline in one image without a trained model.

    TODO(student): write `detect`.  A correct implementation must handle

    - pictures without a pipeline: the answer is None, never a guess,
    - a colour cast and haze that change with water, depth and distance,
    - lamps that light only a part of the picture, and floating particles,
    - a pipeline that is partly buried, covered by growth or cut off by the picture border,
    - joints, welds, stains and defects, which still belong to the pipeline,
    - the time: an image arrives every 100 ms.
    """

    def __init__(self, parameters: ClassicalVisionParameters) -> None:
        """
        Keep the settings.

        :param parameters: settings of the detector.
        """
        self.parameters = parameters

    def detect(self, frame: CameraFrame) -> PipelineMask | None:
        """
        Find the pipeline in one image.

        :param frame: picture (RGB, uint8, read-only) with its time and camera.
        :return: mask of the same size as the picture with 0 and 255 and a confidence from 0 to 1,
            or None when no pipeline is visible.
        """
        raise NotImplementedError('TODO(student): ClassicalPipelineDetector.detect')
