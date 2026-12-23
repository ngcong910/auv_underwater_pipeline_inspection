"""
From a pipeline mask to centre line and pose: SKELETON, to be written by the student.

perception_node calls both methods for every published mask.  The results go to
/auv/perception/pipeline_centerline and /auv/perception/pipeline_pose.
"""

from __future__ import annotations

from dataclasses import dataclass

from auv_perception.interfaces import (
    CameraFrame, PipelineCenterline, PipelineMask, PipelinePose)


@dataclass(frozen=True)
class PipelineGeometryParameters:
    """
    Settings, ROS parameters `pipeline_geometry.*`.

    Fields may be added or changed: perception_node declares one ROS parameter for every field.
    The camera mount is a copy of simulation/vehicles/auv_white/vehicle.yaml and has not been
    measured on the real robot.
    """

    enabled: bool = True
    """False = perception_node never calls this module."""
    pipe_diameter: float = 0.5
    """Outer diameter of the pipeline [m], known from the generated scene."""
    camera_position: tuple[float, float, float] = (0.300, 0.0, 0.0)
    """Optical centre of the camera in the body frame [m] (assumption)."""
    camera_tilt_down_deg: float = 35.0
    """Angle of the view axis below the forward axis of the body [deg] (assumption)."""


class PipelineGeometry:
    """
    Measure where the pipeline lies, first in the picture and then relative to the vehicle.

    TODO(student): write both methods.  A correct implementation must handle

    - masks with holes, separate pieces and wrong pixels at the edge,
    - every direction of the pipeline in the picture, also across it,
    - a pipeline that is only partly inside the picture or partly buried,
    - bends: the line in the picture is then no straight line,
    - the camera is tilted and does not sit at the body origin,
    - roll and pitch of the vehicle are not known here: the result is relative to the body,
    - a covariance that shows how good the measurement is in every direction,
    - pictures that allow no answer: None is better than a wrong pose.
    """

    def __init__(self, parameters: PipelineGeometryParameters) -> None:
        """
        Keep the settings.

        :param parameters: pipe diameter and camera mount.
        """
        self.parameters = parameters

    def centerline(self, mask: PipelineMask, frame: CameraFrame) -> PipelineCenterline | None:
        """
        Find the centre line of the pipeline in the picture.

        :param mask: pixels of the pipeline.
        :param frame: picture that the mask belongs to.
        :return: at least two points in normalised image coordinates, ordered from the lower image
            border (near) to the upper one, or None.
        """
        raise NotImplementedError('TODO(student): PipelineGeometry.centerline')

    def pose(self, mask: PipelineMask, line: PipelineCenterline,
             frame: CameraFrame) -> PipelinePose | None:
        """
        Compute place and direction of the pipeline in the body frame of the vehicle.

        :param mask: pixels of the pipeline.
        :param line: result of `centerline` for the same picture.
        :param frame: picture with its camera; the node calls this method only when the camera is
            known.
        :return: pose [m, unit quaternion] with covariance, or None.
        """
        raise NotImplementedError('TODO(student): PipelineGeometry.pose')
