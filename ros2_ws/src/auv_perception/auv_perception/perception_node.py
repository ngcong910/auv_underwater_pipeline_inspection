"""
ROS 2 node of the perception package.

The node connects the camera with the modules of this package and contains no vision algorithm:

- camera image -> ImagePreprocessor -> /auv/perception/image_preprocessed,
- enhancement model (if there is one) -> /auv/perception/image_enhanced; the following steps then
  work on the enhanced picture,
- ClassicalPipelineDetector or a pipeline model (parameter `mask_source`)
  -> /auv/perception/pipeline_mask (mono8, 255 = pipeline),
- PipelineGeometry -> /auv/perception/pipeline_centerline, points in normalised image coordinates
  (0 to 1, x right, y down) from the lower image border to the upper one,
  and /auv/perception/pipeline_pose in the body frame of the vehicle (see PipelinePose),
- defect model -> DefectProcessor -> /auv/perception/defects, boxes in pixels of the preprocessed
  image,
- state of camera, models and modules -> /auv/perception/status.

All results carry the time stamp of the camera image.  A topic stays silent as long as the module
behind it is missing: an empty defect list means "looked and found nothing", never "not looked".
The status topic says "no trained model loaded" until a backend has really loaded a model.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import sys
import time
from typing import Any

from ament_index_python.packages import get_package_share_directory
from auv_perception.classical_vision import ClassicalPipelineDetector
from auv_perception.configuration import (
    PERCEPTION_GROUPS, RELIABLE, SOURCE_CLASSICAL, SOURCE_MODEL)
from auv_perception.defect_processing import DefectProcessor
from auv_perception.image_preprocessing import (
    image_to_message, ImageFormatError, ImagePreprocessor)
from auv_perception.inference import (
    CLASS_PIPELINE, InferenceBackend, InferenceParameters, ModelRegistry, ModelSpec, NOT_LOADED,
    TASK_DEFECTS, TASK_ENHANCEMENT, TASK_PIPELINE)
from auv_perception.interfaces import (
    BODY_FRAME, CameraFrame, CameraModel, DefectList, InferenceResult, PIPELINE_PIXEL,
    PipelineCenterline, PipelineMask, PipelinePose)
from auv_perception.node_support import (
    Level, load_parameters, ModuleGuard, StatusEntry, to_diagnostic_array)
from auv_perception.pipeline_geometry import PipelineGeometry
from auv_perception.pose_log import SPACING_TIME, SpacingRule
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import Point32, PolygonStamped, PoseWithCovarianceStamped
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

TOPIC_IMAGE = '/auv/sensors/camera/image_raw'
TOPIC_CAMERA_INFO = '/auv/sensors/camera/camera_info'
TOPIC_PREPROCESSED = '/auv/perception/image_preprocessed'
TOPIC_ENHANCED = '/auv/perception/image_enhanced'
TOPIC_MASK = '/auv/perception/pipeline_mask'
TOPIC_CENTERLINE = '/auv/perception/pipeline_centerline'
TOPIC_POSE = '/auv/perception/pipeline_pose'
TOPIC_DEFECTS = '/auv/perception/defects'
TOPIC_STATUS = '/auv/perception/status'

DETECTOR = 'classical_vision'
GEOMETRY = 'pipeline_geometry'
DEFECTS = 'defect_processing'
INFERENCE = 'inference'


@dataclass
class ModelSlot:
    """One place where a trained model can be used."""

    task: str
    """Task of the model."""
    reason: str = NOT_LOADED
    """Why no model is loaded."""
    spec: ModelSpec | None = None
    """Description of the selected model."""
    backend: InferenceBackend | None = None
    """Backend with the loaded model, None as long as nothing is loaded."""
    runs: int = 0
    """Number of images."""
    failed: bool = False
    """True when the last run failed."""
    latency_ms: float = 0.0
    """Smoothed duration of one run [ms]."""
    confidence: float = 0.0
    """Confidence of the last result, 0 to 1."""

    @property
    def module(self) -> str:
        """Return the name of the backend in the log and in the status topic."""
        return f'{INFERENCE}_{self.task}'


def check_size(name: str, array: np.ndarray, frame: CameraFrame) -> None:
    """Raise a ValueError when an array does not have the size of the picture."""
    if array.shape[:2] != frame.image.shape[:2]:
        raise ValueError(f'{name} has the size {array.shape[:2]}, the picture has '
                         f'{frame.image.shape[:2]}')


def check_result(task: str, result: InferenceResult, frame: CameraFrame) -> None:
    """Raise a ValueError when the result of a model does not fit its task or the picture."""
    if task == TASK_DEFECTS and result.boxes is not None:
        return
    name = 'picture' if task == TASK_ENHANCEMENT else 'label_image'
    array = getattr(result, name)
    if array is None:
        raise ValueError(f'InferenceResult.{name} is empty, the task {task} needs it')
    check_size(f'InferenceResult.{name}', array, frame)


class PerceptionNode(Node):
    """Connect camera, vision modules, models and output topics."""

    def __init__(self, **options: Any) -> None:
        """
        Read the parameters, look for models and connect the topics.

        :param options: passed on to rclpy.node.Node, used by tests to set parameters.
        """
        super().__init__('perception_node', **options)
        loaded = {group: load_parameters(self, group, cls)
                  for group, cls in PERCEPTION_GROUPS.items()}
        self.settings, self.camera_settings = loaded[''], loaded['camera']

        self.preprocessor = ImagePreprocessor(loaded['preprocessing'])
        self.detector = ClassicalPipelineDetector(loaded[DETECTOR])
        self.geometry = PipelineGeometry(loaded[GEOMETRY])
        self.defect_processor = DefectProcessor(loaded[DEFECTS])
        self.modules = ModuleGuard(self.log_warning, self.log_error)
        self.modules.register(DETECTOR, loaded[DETECTOR].enabled
                              and self.settings.mask_source == SOURCE_CLASSICAL,
                              self.detector.detect)
        self.modules.register(GEOMETRY, loaded[GEOMETRY].enabled, self.geometry.centerline,
                              self.geometry.pose)
        self.modules.register(DEFECTS, loaded[DEFECTS].enabled, self.defect_processor.process)

        rate = self.settings.max_rate_hz
        self.rate_limit = SpacingRule(SPACING_TIME, 1.0 / rate, 1.0) if rate > 0.0 else None
        self.images = 0
        self.processed = 0
        self.last_image = float('-inf')
        self.image_period = 0.0
        self.processing_ms = 0.0
        self.mask_confidence = 0.0
        self.problems: dict[str, str] = {}

        self.preprocessed_out = self.create_publisher(Image, TOPIC_PREPROCESSED, 1)
        self.enhanced_out = self.create_publisher(Image, TOPIC_ENHANCED, 1)
        self.mask_out = self.create_publisher(Image, TOPIC_MASK, 1)
        self.centerline_out = self.create_publisher(PolygonStamped, TOPIC_CENTERLINE, 10)
        self.pose_out = self.create_publisher(PoseWithCovarianceStamped, TOPIC_POSE, 10)
        self.defects_out = self.create_publisher(Detection2DArray, TOPIC_DEFECTS, 10)
        self.status_out = self.create_publisher(DiagnosticArray, TOPIC_STATUS, 10)

        self.models = {task: ModelSlot(task)
                       for task in (TASK_ENHANCEMENT, TASK_PIPELINE, TASK_DEFECTS)}
        self.load_models(loaded[INFERENCE])

        reliable = self.camera_settings.reliability == RELIABLE
        qos = QoSProfile(depth=1, reliability=(
            ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT))
        self.create_subscription(CameraInfo, TOPIC_CAMERA_INFO, self.on_camera_info, qos)
        self.create_subscription(Image, TOPIC_IMAGE, self.on_image, qos)
        self.create_timer(1.0 / self.settings.status_rate_hz, self.on_status)
        self.get_logger().info(
            f'perception_node started: pipeline mask from "{self.settings.mask_source}", '
            f'still to be written: {", ".join(self.modules.unfinished()) or "nothing"}')

    # ------------------------------------------------------------------------------------ helpers
    def now(self) -> float:
        """Return the ROS time in seconds."""
        return self.get_clock().now().nanoseconds * 1e-9

    def log_warning(self, text: str) -> None:
        """Write a warning; rclpy wants a separate line of code for every severity."""
        self.get_logger().warning(text)

    def log_error(self, text: str) -> None:
        """Write an error."""
        self.get_logger().error(text)

    def note_problem(self, source: str, text: str) -> None:
        """Remember a problem of an input for the status; a new text also goes to the log."""
        if text and self.problems.get(source) != text:
            self.log_error(f'{source}: {text}')
        self.problems[source] = text

    # ------------------------------------------------------------------------------------- models
    def load_models(self, parameters: InferenceParameters) -> None:
        """Look for models once at the start and hand them to the backend of the student."""
        if not parameters.enabled:
            for slot in self.models.values():
                slot.reason = f'{NOT_LOADED}: switched off by the parameter inference.enabled'
            return
        folder = (Path(parameters.weights_dir).expanduser() if parameters.weights_dir
                  else Path(get_package_share_directory('auv_perception')) / 'weights')
        registry = ModelRegistry(folder)
        for problem in registry.problems:
            self.log_error(f'model ignored: {problem}')
        names = {TASK_ENHANCEMENT: parameters.enhancement_model,
                 TASK_PIPELINE: parameters.pipeline_model, TASK_DEFECTS: parameters.defect_model}
        for task, slot in self.models.items():
            slot.spec, slot.reason = registry.select(task, names[task])
            if slot.spec is not None:
                self.load_model(slot, slot.spec, InferenceBackend(parameters))
        if all(slot.spec is None for slot in self.models.values()):
            self.modules.register(INFERENCE, True, InferenceBackend.load, InferenceBackend.run)
        for slot in self.models.values():
            text = 'loaded ' + slot.spec.name if slot.backend and slot.spec else slot.reason
            self.get_logger().info(f'{slot.task}: {text}')

    def load_model(self, slot: ModelSlot, spec: ModelSpec, backend: InferenceBackend) -> None:
        """Load one model; the slot stays empty when the backend cannot do it."""
        self.modules.register(slot.module, True, backend.load, backend.run)
        if self.modules.run(slot.module, backend.load, spec):
            slot.backend, slot.reason = backend, ''
        elif not self.modules.is_available(slot.module):
            slot.reason = (f'{NOT_LOADED}: the files of "{spec.name}" are complete, but '
                           'InferenceBackend is not implemented yet')
        else:
            slot.reason = f'{NOT_LOADED}: loading "{spec.name}" failed, see the log'

    def run_model(self, task: str, frame: CameraFrame) -> InferenceResult | None:
        """Run the model of a task; return None without a model or after a failure."""
        slot = self.models[task]
        if slot.backend is None:
            return None
        start = time.perf_counter()
        result = self.modules.call(slot.module, slot.backend.run, frame, expect=InferenceResult,
                                   check=lambda found: check_result(task, found, frame))
        duration = 1000.0 * (time.perf_counter() - start)
        slot.runs += 1
        slot.failed = result is None
        slot.latency_ms += (duration - slot.latency_ms) * (1.0 if slot.runs == 1 else 0.1)
        if result is not None:
            slot.confidence = result.confidence
        return result

    # -------------------------------------------------------------------------------------- input
    def on_camera_info(self, message: CameraInfo) -> None:
        """Take the calibration that belongs to the images."""
        try:
            self.preprocessor.set_camera(CameraModel.from_camera_info(message))
        except ValueError as error:
            self.note_problem('camera_info', str(error))

    def on_image(self, message: Image) -> None:
        """Process one camera image from the message to the last output."""
        now = self.now()
        if self.images and now > self.last_image:
            period = now - self.last_image
            self.image_period += (period - self.image_period) * (0.1 if self.images > 1 else 1.0)
        self.images += 1
        self.last_image = now
        if self.rate_limit is not None:
            if not self.rate_limit.due(now):
                return
            self.rate_limit.taken(now)
        start = time.perf_counter()
        try:
            frame = self.preprocessor.process(message)
        except ImageFormatError as error:
            self.note_problem('image', str(error))
            return
        self.note_problem('image', '')
        self.process(frame, message.header)
        self.processed += 1
        duration = 1000.0 * (time.perf_counter() - start)
        self.processing_ms += (duration - self.processing_ms) * (
            1.0 if self.processed == 1 else 0.1)

    def process(self, frame: CameraFrame, header: Any) -> None:
        """Run all modules on one preprocessed picture and publish what they return."""
        self.publish_picture(self.preprocessed_out, frame.image, 'rgb8', header)
        enhanced = self.run_model(TASK_ENHANCEMENT, frame)
        if enhanced is not None:
            self.publish_picture(self.enhanced_out, enhanced.picture, 'rgb8', header)
            frame = replace(frame, image=enhanced.picture)
        mask = self.find_pipeline(frame)
        if mask is not None:
            self.publish_picture(self.mask_out, mask.mask, 'mono8', header)
            self.measure_pipeline(mask, frame, header)
        self.find_defects(mask, frame, header)

    def find_pipeline(self, frame: CameraFrame) -> PipelineMask | None:
        """Return the pipeline mask from the selected source, None when there is none."""
        mask = None
        if self.settings.mask_source == SOURCE_CLASSICAL:
            mask = self.modules.call(
                DETECTOR, self.detector.detect, frame, expect=PipelineMask,
                check=lambda found: check_size('PipelineMask.mask', found.mask, frame))
        elif self.settings.mask_source == SOURCE_MODEL:
            result = self.run_model(TASK_PIPELINE, frame)
            spec = self.models[TASK_PIPELINE].spec
            if result is not None and spec is not None:
                pipeline = result.label_image == spec.class_names.index(CLASS_PIPELINE)
                if pipeline.any():  # an empty mask is no pipeline, not a pipeline without pixels
                    mask = PipelineMask(np.where(pipeline, PIPELINE_PIXEL, 0).astype(np.uint8),
                                        result.confidence)
        self.mask_confidence = 0.0 if mask is None else mask.confidence
        return mask

    def measure_pipeline(self, mask: PipelineMask, frame: CameraFrame, header: Any) -> None:
        """Publish centre line and pose of the pipeline."""
        line = self.modules.call(GEOMETRY, self.geometry.centerline, mask, frame,
                                 expect=PipelineCenterline)
        if line is None:
            return
        self.publish_centerline(line, header)
        if frame.camera is None:
            self.note_problem('camera_info', 'no calibration for this image size received, '
                                             'the pipeline pose cannot be computed')
            return
        self.note_problem('camera_info', '')
        pose = self.modules.call(GEOMETRY, self.geometry.pose, mask, line, frame,
                                 expect=PipelinePose)
        if pose is not None:
            self.publish_pose(pose, header)

    def find_defects(self, mask: PipelineMask | None, frame: CameraFrame, header: Any) -> None:
        """Publish the defects; nothing is published without a model and a processor."""
        result = self.run_model(TASK_DEFECTS, frame)
        spec = self.models[TASK_DEFECTS].spec
        if result is None or spec is None:
            return
        found = self.modules.call(DEFECTS, self.defect_processor.process, result,
                                  spec.class_names, mask, frame, expect=DefectList)
        if found is not None:
            self.publish_defects(found, header)

    # ------------------------------------------------------------------------------------- output
    def publish_picture(self, publisher: Any, picture: np.ndarray, encoding: str,
                        header: Any) -> None:
        """Send a picture with the header of the camera image, if somebody listens."""
        if publisher.get_subscription_count() > 0:
            publisher.publish(image_to_message(picture, encoding, header, Image))

    def publish_centerline(self, line: PipelineCenterline, header: Any) -> None:
        """Send the centre line in normalised image coordinates."""
        message = PolygonStamped()
        message.header.stamp = header.stamp
        message.header.frame_id = header.frame_id
        message.polygon.points = [Point32(x=float(x), y=float(y)) for x, y in line.points]
        self.centerline_out.publish(message)

    def publish_pose(self, pose: PipelinePose, header: Any) -> None:
        """Send the pose of the pipeline in the body frame of the vehicle."""
        message = PoseWithCovarianceStamped()
        message.header.stamp = header.stamp
        message.header.frame_id = BODY_FRAME
        position, turn = message.pose.pose.position, message.pose.pose.orientation
        position.x, position.y, position.z = map(float, pose.position)
        turn.x, turn.y, turn.z, turn.w = map(float, pose.orientation)
        message.pose.covariance = np.asarray(pose.covariance, dtype=np.float64).reshape(36)
        self.pose_out.publish(message)

    def publish_defects(self, found: DefectList, header: Any) -> None:
        """Send the defects of one image; an empty list says that nothing was found."""
        message = Detection2DArray()
        message.header.stamp = header.stamp
        message.header.frame_id = header.frame_id
        for defect in found.defects:
            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = defect.class_name
            hypothesis.hypothesis.score = float(defect.score)
            detection = Detection2D()
            detection.header.stamp = header.stamp
            detection.header.frame_id = header.frame_id
            detection.results = [hypothesis]
            detection.bbox.center.position.x = float(defect.center_x)
            detection.bbox.center.position.y = float(defect.center_y)
            detection.bbox.size_x = float(defect.width)
            detection.bbox.size_y = float(defect.height)
            detection.id = defect.track_id
            message.detections.append(detection)
        self.defects_out.publish(message)

    def on_status(self) -> None:
        """Publish the state of camera, models and modules."""
        entries = [self.camera_status()]
        for slot in self.models.values():
            entries.append(self.model_status(slot))
        entries += self.modules.entries('perception/module/')
        self.status_out.publish(to_diagnostic_array(entries, self.get_clock().now().to_msg()))

    def camera_status(self) -> StatusEntry:
        """Describe the camera input."""
        silent = self.now() - self.last_image
        problems = [text for text in self.problems.values() if text]
        if not self.images:
            level, text = Level.WARN, f'no image received on {TOPIC_IMAGE}'
        elif not 0.0 <= silent <= self.camera_settings.timeout_s:
            level, text = Level.STALE, f'camera silent for {silent:.1f} s'
        elif problems:
            level, text = Level.ERROR, '; '.join(problems)
        else:
            level, text = Level.OK, 'receiving'
        rate = f'{1.0 / self.image_period:.1f}' if self.image_period > 0.0 else ''
        return StatusEntry('perception/camera', level, text, {
            'images': self.images, 'processed': self.processed, 'rate_hz': rate,
            'processing_ms': f'{self.processing_ms:.1f}',
            'calibrated': self.preprocessor.camera is not None,
            'mask_source': self.settings.mask_source,
            'mask_confidence': f'{self.mask_confidence:.2f}'})

    def model_status(self, slot: ModelSlot) -> StatusEntry:
        """Describe one model; the text says clearly when no trained model is loaded."""
        name = f'perception/model/{slot.task}'
        if slot.backend is None or slot.spec is None:
            return StatusEntry(name, Level.WARN, slot.reason)
        values = {
            'architecture': slot.spec.architecture, 'checkpoint': slot.spec.checkpoint_file.name,
            'input': f'{slot.spec.input_width} x {slot.spec.input_height}', 'runs': slot.runs,
            'latency_ms': f'{slot.latency_ms:.1f}', 'confidence': f'{slot.confidence:.2f}'}
        if slot.failed:
            return StatusEntry(name, Level.ERROR, f'model {slot.spec.name} failed', values)
        return StatusEntry(name, Level.OK, f'model {slot.spec.name} loaded', values)


def main(args: list[str] | None = None) -> int:
    """Run the node until Ctrl+C; return 1 when a parameter is wrong."""
    rclpy.init(args=args)
    node = None
    try:
        node = PerceptionNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        # rclpy raises RCLError when Ctrl+C closes the context while spin() builds its wait set
        if rclpy.ok():
            raise
    except ValueError as error:
        if node is not None:
            raise
        print(f'perception_node cannot start: {error}', file=sys.stderr)
        return 1
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
