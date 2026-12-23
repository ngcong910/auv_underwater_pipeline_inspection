"""Checks of the whole package: settings, dependencies and the rules of the project."""

import ast
import dataclasses
from pathlib import Path
import re
import sys
import unittest
import xml.etree.ElementTree as ElementTree

from auv_perception.classical_vision import (
    ClassicalPipelineDetector, ClassicalVisionParameters)
from auv_perception.configuration import (
    CameraParameters, NodeParameters, PERCEPTION_GROUPS, RECORDER_GROUPS, RecorderParameters)
from auv_perception.defect_processing import DefectProcessingParameters, DefectProcessor
from auv_perception.inference import InferenceBackend, InferenceParameters
from auv_perception.interfaces import (
    Defect, DefectList, InferenceResult, PipelineCenterline, PipelineMask, PipelinePose)
from auv_perception.node_support import coerce_value, has_open_task
from auv_perception.pipeline_geometry import PipelineGeometry, PipelineGeometryParameters
import numpy as np
import yaml

PACKAGE = Path(__file__).resolve().parents[1]
SOURCES = sorted((PACKAGE / 'auv_perception').glob('*.py'))
NODES = ('perception_node.py', 'dataset_recorder.py')
GROUPS = {**PERCEPTION_GROUPS, **RECORDER_GROUPS}
SYSTEM_PACKAGES = {'numpy': 'python3-numpy', 'yaml': 'python3-yaml', 'cv2': 'python3-opencv'}


def find_vehicle_file():
    """Return the path of vehicle.yaml, None outside the complete repository."""
    for folder in PACKAGE.parents:
        path = folder / 'simulation' / 'vehicles' / 'auv_white' / 'vehicle.yaml'
        if path.is_file():
            return path
    return None


class TestSettingsFile(unittest.TestCase):
    """The names and values in config/perception.yaml."""

    def setUp(self):
        text = (PACKAGE / 'config' / 'perception.yaml').read_text(encoding='utf-8')
        tree = yaml.safe_load(text)['/**']['ros__parameters']
        self.groups = {name: value for name, value in tree.items() if isinstance(value, dict)}
        self.groups[''] = {name: value for name, value in tree.items()
                           if not isinstance(value, dict)}

    def test_names(self):
        """A misspelled name would be ignored by ROS without a message."""
        self.assertEqual(set(self.groups), set(GROUPS))
        for group, cls in GROUPS.items():
            with self.subTest(group=group):
                self.assertEqual(set(self.groups[group]),
                                 {item.name for item in dataclasses.fields(cls)})

    def test_values(self):
        """All values have the right type and pass the checks of their dataclass."""
        for group, cls in GROUPS.items():
            values = {item.name: coerce_value(f'{group}.{item.name}',
                                              self.groups[group][item.name], item.default)
                      for item in dataclasses.fields(cls)}
            self.assertIsInstance(cls(**values), cls)

    def test_wrong_values_are_refused(self):
        for cls, changes in (
                (NodeParameters, {'mask_source': 'magic'}),
                (NodeParameters, {'max_rate_hz': -1.0}),
                (NodeParameters, {'status_rate_hz': 0.0}),
                (CameraParameters, {'timeout_s': 0.0}),
                (CameraParameters, {'reliability': 'maybe'}),
                (RecorderParameters, {'spacing': 'often'}),
                (RecorderParameters, {'distance_m': 0.0}),
                (RecorderParameters, {'interval_s': 0.0}),
                (RecorderParameters, {'image_format': 'bmp'}),
                (RecorderParameters, {'jpeg_quality': 0})):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                cls(**changes)

    def test_camera_mount_matches_the_vehicle(self):
        """The YAML file repeats numbers of vehicle.yaml, which is the source."""
        path = find_vehicle_file()
        if path is None:
            self.skipTest('vehicle.yaml is not part of this workspace')
        camera = yaml.safe_load(path.read_text(encoding='utf-8'))['sensors']['camera']
        group = self.groups['pipeline_geometry']
        self.assertEqual(group['camera_position'], camera['position_m']['value'])
        self.assertEqual(group['camera_tilt_down_deg'], camera['tilt_down_deg']['value'])


class TestSkeletons(unittest.TestCase):
    """A function is either written or says clearly that it is missing."""

    def test_missing_functions_name_themselves(self):
        detector = ClassicalPipelineDetector(ClassicalVisionParameters())
        geometry = PipelineGeometry(PipelineGeometryParameters())
        processor = DefectProcessor(DefectProcessingParameters())
        backend = InferenceBackend(InferenceParameters())
        for function, arguments in (
                (detector.detect, 1), (geometry.centerline, 2), (geometry.pose, 3),
                (processor.process, 4), (backend.load, 1), (backend.run, 1)):
            name = function.__qualname__
            if has_open_task(function):
                with self.assertRaisesRegex(NotImplementedError, re.escape(name)):
                    function(*[None] * arguments)


class TestResults(unittest.TestCase):
    """The node refuses results that cannot be published."""

    def test_good_results(self):
        PipelineMask(np.zeros((4, 6), np.uint8), 0.5).check()
        PipelineCenterline(np.array([[0.5, 1.0], [0.4, 0.0]])).check()
        PipelinePose(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), np.eye(6)).check()
        DefectList(()).check()
        DefectList((Defect('crack', 0.9, 10.0, 20.0, 5.0, 2.0),)).check()
        InferenceResult(boxes=np.zeros((0, 4)), scores=np.zeros(0), class_ids=np.zeros(0)).check()

    def test_bad_results(self):
        for wrong in (
                PipelineMask(np.zeros((4, 6)), 0.5), PipelineMask(np.ones((4, 6), np.uint8), 0.5),
                PipelineMask(np.zeros((4, 6), np.uint8), 1.5),
                PipelineMask(np.zeros((4, 6, 1), np.uint8), 0.5),
                PipelineCenterline(np.array([[0.5, 1.0]])),
                PipelineCenterline(np.array([[300.0, 400.0], [300.0, 0.0]])),
                PipelinePose(np.zeros(3), np.zeros(4), np.eye(6)),
                PipelinePose(np.full(3, np.nan), np.array([0.0, 0.0, 0.0, 1.0]), np.eye(6)),
                DefectList((Defect('crack', 0.9, 10.0, 20.0, 0.0, 2.0),)), DefectList(('crack',)),
                DefectList((Defect('crack', 0.9, 10.0, 20.0, 5.0, 2.0, track_id=7),)),
                PipelineMask([[0, 255]], 0.5), PipelineCenterline([(0.5, 1.0), (0.5, 0.0)]),
                InferenceResult(picture=[[[0, 0, 0]]]), InferenceResult(boxes=np.zeros((1, 4))),
                InferenceResult(boxes=np.zeros((2, 4)), scores=np.zeros(3), class_ids=np.zeros(2)),
                InferenceResult(picture=np.zeros((4, 6, 3))), InferenceResult(confidence=2.0)):
            with self.subTest(result=wrong), self.assertRaises((TypeError, ValueError)):
                wrong.check()


class TestProjectRules(unittest.TestCase):
    """Rules that a later change must not break."""

    def test_ground_truth_only_in_the_recorder(self):
        """The true state of the simulator must not reach the perception."""
        for path in SOURCES:
            if path.name != 'dataset_recorder.py':
                self.assertNotIn('ground_truth', path.read_text(encoding='utf-8'), path.name)

    def test_recorder_publishes_nothing(self):
        text = (PACKAGE / 'auv_perception' / 'dataset_recorder.py').read_text(encoding='utf-8')
        self.assertNotIn('create_publisher', text)

    def test_shared_file_is_the_same_in_both_packages(self):
        """Compare the copies of node_support.py, see the explanation in the file itself."""
        other = PACKAGE.parent / 'auv_navigation' / 'auv_navigation' / 'node_support.py'
        if not other.is_file():
            self.skipTest('auv_navigation is not next to this package')
        own = PACKAGE / 'auv_perception' / 'node_support.py'
        self.assertEqual(own.read_text(encoding='utf-8'), other.read_text(encoding='utf-8'))

    def test_only_the_nodes_need_ros(self):
        """Everything else can be tested without ROS."""
        for path in SOURCES:
            if path.name in (*NODES, 'node_support.py'):
                continue
            self.assertNotRegex(path.read_text(encoding='utf-8'),
                                r'(?m)^\s*(import|from) (rclpy|\w+_msgs|\w+_interfaces|ament)')

    def test_dependencies(self):
        """package.xml lists every imported package."""
        root = ElementTree.parse(PACKAGE / 'package.xml').getroot()
        listed = {element.text for element in root if element.tag.endswith('depend')}
        used = set()
        for path in SOURCES:
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                if isinstance(node, ast.Import):
                    used |= {alias.name.split('.')[0] for alias in node.names}
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    used.add(node.module.split('.')[0])
        used -= set(sys.stdlib_module_names) | {'auv_perception', '__future__'}
        self.assertEqual({SYSTEM_PACKAGES.get(name, name) for name in used} - listed, set())

    def test_programs_exist(self):
        """Every program in setup.py has its module with a main function."""
        text = (PACKAGE / 'setup.py').read_text(encoding='utf-8')
        programs = re.findall(r"'(\w+) = auv_perception\.(\w+):main'", text)
        self.assertEqual([name for name, _ in programs], ['perception_node', 'dataset_recorder'])
        for _, module in programs:
            source = (PACKAGE / 'auv_perception' / f'{module}.py').read_text(encoding='utf-8')
            self.assertIn('\ndef main(', source)


if __name__ == '__main__':
    unittest.main()
