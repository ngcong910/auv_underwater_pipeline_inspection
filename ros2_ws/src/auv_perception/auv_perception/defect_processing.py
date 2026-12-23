"""
From the raw output of a defect model to a list of defects: SKELETON, to be written by the student.

perception_node calls this module after every run of the defect model and publishes the result as
/auv/perception/defects.  Without a trained model it is never called and nothing is published.
"""

from __future__ import annotations

from dataclasses import dataclass

from auv_perception.interfaces import CameraFrame, DefectList, InferenceResult, PipelineMask


@dataclass(frozen=True)
class DefectProcessingParameters:
    """
    Settings, ROS parameters `defect_processing.*`.

    Fields may be added or changed: perception_node declares one ROS parameter for every field.
    """

    enabled: bool = True
    """False = perception_node never calls this module."""
    min_score: float = 0.5
    """Smallest confidence of a reported defect, 0 to 1 (assumption, not tuned)."""


class DefectProcessor:
    """
    Decide which findings of the model are reported as defects.

    TODO(student): write `process`.  A correct implementation must handle

    - class indices of the model and the names `crack` and `corrosion`,
    - several findings for the same defect in one image,
    - the same defect in many images one after the other,
    - findings next to the pipeline, on joints, welds and stains,
    - a model that worked on another picture size than the one the boxes are reported in,
    - an empty result means "looked and found nothing" and must be returned as such.
    """

    def __init__(self, parameters: DefectProcessingParameters) -> None:
        """
        Keep the settings.

        :param parameters: settings of the processing.
        """
        self.parameters = parameters

    def process(self, result: InferenceResult, class_names: tuple[str, ...],
                mask: PipelineMask | None, frame: CameraFrame) -> DefectList:
        """
        Convert the output of the model for one image.

        :param result: raw output of the defect model.
        :param class_names: names of the class indices, from the description file of the model.
        :param mask: pixels of the pipeline in the same picture, None when not known.
        :param frame: the preprocessed picture; boxes are given in its pixels.
        :return: defects to report, an empty list when there are none.
        """
        raise NotImplementedError('TODO(student): DefectProcessor.process')
