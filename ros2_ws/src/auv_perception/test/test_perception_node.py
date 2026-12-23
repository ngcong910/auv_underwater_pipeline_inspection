"""Test of the running perception node: needs ROS 2 with the message packages, else skipped."""

import importlib.util
import os
from pathlib import Path
import tempfile
import time
import unittest

HAVE_ROS = importlib.util.find_spec('rclpy') is not None
if HAVE_ROS:  # an import error after this point is a real failure and must be seen
    import array

    from auv_perception import perception_node
    from auv_perception.interfaces import (
        Defect, DefectList, InferenceResult, PipelineCenterline, PipelineMask, PipelinePose)
    from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
    from geometry_msgs.msg import PolygonStamped, PoseWithCovarianceStamped
    import numpy as np
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from sensor_msgs.msg import CameraInfo, Image
    from vision_msgs.msg import Detection2DArray
    import yaml

CONFIG = Path(__file__).resolve().parents[1] / 'config' / 'perception.yaml'
WIDTH, HEIGHT = 120, 80
OUTPUTS = ('image_preprocessed', 'image_enhanced', 'pipeline_mask', 'pipeline_centerline',
           'pipeline_pose', 'defects', 'status')


def setUpModule():
    """Use an own ROS domain: tests that run in parallel and a simulator must not interfere."""
    os.environ['ROS_DOMAIN_ID'] = '72'
    os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'


class FixedDetector:
    """Stands in for the module of the student: always the same vertical band."""

    def detect(self, frame):
        mask = np.zeros(frame.image.shape[:2], np.uint8)
        mask[:, 20:40] = 255
        return PipelineMask(mask, 0.75)


class FixedGeometry:
    """Always the same line and pose."""

    def centerline(self, mask, frame):
        return PipelineCenterline(np.array([[0.5, 1.0], [0.25, 0.0]]))

    def pose(self, mask, line, frame):
        return PipelinePose(np.array([1.5, -0.25, 1.0]), np.array([0.0, 0.0, 0.0, 1.0]),
                            0.01 * np.eye(6))


class FixedBackend:
    """A backend that answers without a network; exists only in this test."""

    loaded = []

    def __init__(self, parameters):
        self.spec = None

    def load(self, spec):
        self.spec = spec
        FixedBackend.loaded.append(spec.name)

    def run(self, frame):
        height, width = frame.image.shape[:2]
        if self.spec.task == 'image_enhancement':
            return InferenceResult(picture=np.full((height, width, 3), 200, np.uint8),
                                   confidence=1.0)
        if self.spec.task == 'pipeline_segmentation':
            labels = np.zeros((height, width), np.uint8)
            if frame.image[0, 0, 0] == 200:  # only when it gets the enhanced picture
                labels[10:, 5:15] = 1
            return InferenceResult(label_image=labels, confidence=0.5)
        return InferenceResult(boxes=np.array([[10.0, 20.0, 30.0, 26.0]]),
                               scores=np.array([0.875]), class_ids=np.array([1]))


class FixedProcessor:
    """Turn every box into a defect."""

    def process(self, result, class_names, mask, frame):
        return DefectList(tuple(
            Defect(class_names[int(index)], float(score), float((box[0] + box[2]) / 2),
                   float((box[1] + box[3]) / 2), float(box[2] - box[0]), float(box[3] - box[1]))
            for box, score, index in zip(result.boxes, result.scores, result.class_ids)))


@unittest.skipUnless(HAVE_ROS, 'ROS 2 (rclpy) is not installed')
class PerceptionTest(unittest.TestCase):
    """Common part: node and probe in one process."""

    def start(self, *options):
        rclpy.init(args=['--ros-args', '--params-file', str(CONFIG), '-p',
                         'preprocessing.output_width:=60', *options])
        self.addCleanup(rclpy.shutdown)
        self.node = perception_node.PerceptionNode()
        self.addCleanup(self.node.destroy_node)
        self.probe = Node('perception_probe')
        self.addCleanup(self.probe.destroy_node)
        self.images = self.probe.create_publisher(Image, '/auv/sensors/camera/image_raw', 10)
        self.infos = self.probe.create_publisher(
            CameraInfo, '/auv/sensors/camera/camera_info', 10)
        self.received = {name: [] for name in OUTPUTS}
        types = dict(zip(OUTPUTS, (Image, Image, Image, PolygonStamped, PoseWithCovarianceStamped,
                                   Detection2DArray, DiagnosticArray)))
        for name, message_type in types.items():
            self.probe.create_subscription(message_type, f'/auv/perception/{name}',
                                           self.received[name].append, 10)
        self.executor = SingleThreadedExecutor()
        self.addCleanup(self.executor.shutdown)
        self.executor.add_node(self.node)
        self.executor.add_node(self.probe)

    def send_image(self, calibrated=True, encoding='rgb8'):
        """Send one camera image with its calibration, like the simulator does."""
        image, info = Image(), CameraInfo()
        image.header.stamp = info.header.stamp = self.probe.get_clock().now().to_msg()
        image.header.frame_id = info.header.frame_id = 'auv/camera'
        image.width, image.height, image.encoding = WIDTH, HEIGHT, encoding
        image.step = 3 * WIDTH
        image.data = array.array('B', bytes([10, 60, 90]) * (WIDTH * HEIGHT))
        info.width, info.height, info.distortion_model = WIDTH, HEIGHT, 'plumb_bob'
        info.d = [0.0] * 5
        focal = 60.0 if calibrated else 0.0
        info.k = [focal, 0.0, 60.0, 0.0, focal, 40.0, 0.0, 0.0, 1.0]
        self.infos.publish(info)
        self.images.publish(image)

    def spin_until(self, condition, seconds=10.0, **image):
        """Send images and run both nodes until the condition holds."""
        end, following = time.monotonic() + seconds, 0.0
        while time.monotonic() < end:
            if image.get('send', True) and time.monotonic() >= following:
                following = time.monotonic() + 0.1
                self.send_image(**{key: value for key, value in image.items() if key != 'send'})
            self.executor.spin_once(timeout_sec=0.01)
            if condition():
                return True
        return False

    def status(self):
        """Return the newest status entries by name."""
        messages = self.received['status']
        return {entry.name: entry for entry in messages[-1].status} if messages else {}

    def values(self, name):
        """Return the details of one status entry, nothing before the first message."""
        entry = self.status().get(name)
        return {pair.key: pair.value for pair in entry.values} if entry else {}


@unittest.skipUnless(HAVE_ROS, 'ROS 2 (rclpy) is not installed')
class TestWithoutModels(PerceptionTest):
    """The folder `weights` is empty, as in the repository."""

    def test_runs_although_nothing_is_written(self):
        with tempfile.TemporaryDirectory() as folder:
            self.start('-p', f'inference.weights_dir:={folder}')
            self.assertTrue(self.spin_until(lambda: self.received['status'], send=False))
            self.assertIn('no image received', self.status()['perception/camera'].message)
            self.assertTrue(self.spin_until(
                lambda: self.received['image_preprocessed']
                and self.status()['perception/camera'].level == DiagnosticStatus.OK))
            self.spin_until(lambda: False, seconds=1.2)
        for name in ('image_enhanced', 'pipeline_mask', 'pipeline_centerline', 'pipeline_pose',
                     'defects'):
            self.assertEqual(self.received[name], [], f'nothing may be invented on {name}')
        entries = self.status()
        for task in ('image_enhancement', 'pipeline_segmentation', 'defect_detection'):
            entry = entries[f'perception/model/{task}']
            self.assertEqual(entry.level, DiagnosticStatus.WARN)
            self.assertIn('no trained model loaded', entry.message)
        for module in ('classical_vision', 'pipeline_geometry', 'defect_processing', 'inference'):
            entry = entries[f'perception/module/{module}']
            self.assertEqual(entry.level, DiagnosticStatus.WARN, module)
            self.assertIn('not implemented', entry.message)
        self.assertEqual(self.values('perception/camera')['mask_source'], 'classical')

    def test_preprocessed_image(self):
        self.start()
        self.assertTrue(self.spin_until(lambda: self.received['image_preprocessed']))
        image = self.received['image_preprocessed'][-1]
        self.assertEqual((image.width, image.height, image.encoding, image.step),
                         (60, 40, 'rgb8', 180))
        self.assertEqual(image.header.frame_id, 'auv/camera')
        self.assertGreater(image.header.stamp.sec, 0)
        self.assertEqual(list(image.data[:3]), [10, 60, 90])

    def test_written_modules_are_connected(self):
        self.start()
        self.node.detector, self.node.geometry = FixedDetector(), FixedGeometry()
        self.assertTrue(self.spin_until(lambda: self.received['pipeline_pose']
                                        and self.received['pipeline_mask']))
        mask = self.received['pipeline_mask'][-1]
        self.assertEqual((mask.width, mask.height, mask.encoding), (60, 40, 'mono8'))
        self.assertEqual((mask.data[19], mask.data[20], mask.data[39], mask.data[40]),
                         (0, 255, 255, 0))
        line = self.received['pipeline_centerline'][-1]
        self.assertEqual([(point.x, point.y) for point in line.polygon.points],
                         [(0.5, 1.0), (0.25, 0.0)])
        self.assertEqual(line.header.frame_id, 'auv/camera')
        pose = self.received['pipeline_pose'][-1]
        self.assertEqual(pose.header.frame_id, 'auv/base_link')
        self.assertAlmostEqual(pose.pose.pose.position.x, 1.5)
        self.assertAlmostEqual(pose.pose.covariance[0], 0.01)
        self.assertEqual(self.received['defects'], [], 'there is no defect model')

    def test_no_pose_without_calibration(self):
        self.start()
        self.node.detector, self.node.geometry = FixedDetector(), FixedGeometry()
        self.assertTrue(self.spin_until(
            lambda: self.received['pipeline_centerline'] and self.status()
            and self.status()['perception/camera'].level == DiagnosticStatus.ERROR,
            calibrated=False))
        self.assertIn('calibration', self.status()['perception/camera'].message)
        self.assertEqual(self.received['pipeline_pose'], [])

    def test_unknown_encoding_is_reported(self):
        self.start()
        self.assertTrue(self.spin_until(
            lambda: self.status()
            and self.status()['perception/camera'].level == DiagnosticStatus.ERROR,
            encoding='bayer_rggb8'))
        self.assertIn('bayer_rggb8', self.status()['perception/camera'].message)

    def test_wrong_result_of_a_module(self):
        self.start()
        self.node.detector.detect = lambda frame: PipelineMask(np.zeros((3, 3), np.uint8), 0.5)
        self.assertTrue(self.spin_until(
            lambda: self.status()
            and self.status()['perception/module/classical_vision'].level
            == DiagnosticStatus.ERROR))
        self.assertIn('PipelineMask.mask has the size',
                      self.status()['perception/module/classical_vision'].message)
        self.assertEqual(self.received['pipeline_mask'], [])

    def test_rate_limit(self):
        self.start('-p', 'max_rate_hz:=2.0')
        self.assertTrue(self.spin_until(lambda: self.node.images >= 1))
        self.spin_until(lambda: False, seconds=2.2)
        self.assertGreaterEqual(self.node.processed, 3)
        self.assertLessEqual(self.node.processed, 6, 'at 0, 0.5, 1, 1.5 and 2 s')
        self.assertGreater(self.node.images, 2 * self.node.processed)


@unittest.skipUnless(HAVE_ROS, 'ROS 2 (rclpy) is not installed')
class TestWithModels(PerceptionTest):
    """Model files are in place."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write_model(self, name, task, output_format, classes):
        """Write a description and a file that stands for the network."""
        tree = {
            'task': task, 'architecture': 'test_net',
            'checkpoint': {'file': f'{name}.onnx', 'format': 'onnx'},
            'input': {'width': 64, 'height': 64, 'channels': 'rgb', 'layout': 'nchw',
                      'dtype': 'float32'},
            'normalisation': {'scale': 255.0, 'mean': [0.0] * 3, 'std': [1.0] * 3},
            'output': {'format': output_format, 'postprocessing': 'none'}}
        if classes:
            tree['classes'] = classes
        (self.folder / f'{name}.onnx').write_bytes(b'not a real network')
        (self.folder / f'{name}.yaml').write_text(yaml.safe_dump(tree), encoding='utf-8')

    def write_all(self):
        self.write_model('enhance', 'image_enhancement', 'image_0_to_1', None)
        self.write_model('pipe', 'pipeline_segmentation', 'segmentation_logits',
                         ['background', 'pipeline'])
        self.write_model('defects', 'defect_detection', 'yolo_raw', ['crack', 'corrosion'])

    def options(self, *more):
        return ('-p', f'inference.weights_dir:={self.folder.as_posix()}', '-p',
                'mask_source:=model', *more)

    def test_files_alone_do_not_count_as_a_loaded_model(self):
        self.write_all()
        self.start(*self.options())
        self.assertTrue(self.spin_until(lambda: self.received['status']))
        entry = self.status()['perception/model/pipeline_segmentation']
        self.assertEqual(entry.level, DiagnosticStatus.WARN)
        self.assertIn('no trained model loaded', entry.message)
        self.assertIn('InferenceBackend is not implemented', entry.message)
        self.spin_until(lambda: False, seconds=0.5)
        self.assertEqual(self.received['pipeline_mask'] + self.received['defects'], [])

    def test_complete_chain(self):
        self.write_all()
        original = perception_node.InferenceBackend
        perception_node.InferenceBackend = FixedBackend
        self.addCleanup(setattr, perception_node, 'InferenceBackend', original)
        FixedBackend.loaded.clear()
        self.start(*self.options())
        self.node.defect_processor = FixedProcessor()
        self.assertEqual(sorted(FixedBackend.loaded), ['defects', 'enhance', 'pipe'])
        self.assertTrue(self.spin_until(
            lambda: all(self.received[name] for name in (
                'image_enhanced', 'pipeline_mask', 'defects'))
            and int(self.values('perception/model/defect_detection').get('runs', 0)) > 1))
        self.assertEqual(self.received['image_enhanced'][-1].data[0], 200)
        mask = self.received['pipeline_mask'][-1]
        self.assertEqual((mask.data[10 * 60 + 5], mask.data[0]), (255, 0))
        found = self.received['defects'][-1]
        self.assertEqual(len(found.detections), 1)
        detection = found.detections[0]
        self.assertEqual(detection.results[0].hypothesis.class_id, 'corrosion')
        self.assertAlmostEqual(detection.results[0].hypothesis.score, 0.875)
        self.assertAlmostEqual(detection.bbox.center.position.x, 20.0)
        self.assertAlmostEqual(detection.bbox.size_y, 6.0)
        entry = self.status()['perception/model/pipeline_segmentation']
        self.assertEqual((entry.level, entry.message), (DiagnosticStatus.OK, 'model pipe loaded'))
        self.assertEqual(self.values('perception/model/pipeline_segmentation')['confidence'],
                         '0.50')

    def test_model_that_fails(self):
        self.write_all()

        class BrokenBackend(FixedBackend):

            def run(self, frame):
                raise RuntimeError('out of memory')

        original = perception_node.InferenceBackend
        perception_node.InferenceBackend = BrokenBackend
        self.addCleanup(setattr, perception_node, 'InferenceBackend', original)
        self.start(*self.options())
        # this processor would answer "nothing found" if it were called after the failure
        self.node.defect_processor.process = lambda *arguments: DefectList(())
        name = 'perception/model/defect_detection'
        self.assertTrue(self.spin_until(
            lambda: name in self.status() and self.status()[name].level == DiagnosticStatus.ERROR))
        self.assertEqual(self.received['defects'], [], 'a failure is not "nothing found"')

    def test_empty_result_of_a_model_is_a_failure(self):
        self.write_all()

        class EmptyBackend(FixedBackend):

            def run(self, frame):
                return InferenceResult()

        original = perception_node.InferenceBackend
        perception_node.InferenceBackend = EmptyBackend
        self.addCleanup(setattr, perception_node, 'InferenceBackend', original)
        self.start(*self.options())
        self.assertTrue(self.spin_until(lambda: self.received['status'] and all(
            self.status()[f'perception/model/{task}'].level == DiagnosticStatus.ERROR
            for task in ('image_enhancement', 'pipeline_segmentation', 'defect_detection'))))
        self.assertIn('is empty', self.status()['perception/module/inference_defect_detection']
                      .message)

    def test_wrong_parameter_ends_the_program_with_a_message(self):
        self.assertEqual(perception_node.main(['--ros-args', '-p', 'mask_source:=magic']), 1)
        self.assertFalse(rclpy.ok())


if __name__ == '__main__':
    unittest.main()
