"""Tests of the search for trained models and of their description files."""

import copy
import hashlib
from pathlib import Path
import re
import tempfile
import unittest

from auv_perception.inference import (
    load_spec, ModelFileError, ModelRegistry, NOT_LOADED, TASK_DEFECTS, TASK_ENHANCEMENT,
    TASK_PIPELINE)
import yaml

README = Path(__file__).resolve().parents[1] / 'weights' / 'README.md'
CONTENT = b'not a real network'
GOOD = {
    'task': 'pipeline_segmentation', 'architecture': 'test_net',
    'checkpoint': {'file': 'pipe.onnx', 'format': 'onnx'},
    'input': {'width': 640, 'height': 448, 'channels': 'rgb', 'layout': 'nchw',
              'dtype': 'float32'},
    'normalisation': {'scale': 255.0, 'mean': [0.5, 0.5, 0.5], 'std': [0.25, 0.25, 0.25]},
    'classes': ['background', 'pipeline'],
    'output': {'format': 'segmentation_logits', 'postprocessing': 'argmax'},
}


class ModelFolder(unittest.TestCase):
    """Common part: a temporary folder with model files."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write(self, name='pipe', network='pipe.onnx', **changes):
        """Write a model; a key like `input__width` changes one value, None removes it."""
        tree = copy.deepcopy(GOOD)
        for key, value in changes.items():
            *groups, last = key.split('__')
            place = tree
            for group in groups:
                place = place[group]
            if value is None:
                del place[last]
            else:
                place[last] = value
        if network:
            (self.folder / network).write_bytes(CONTENT)
        path = self.folder / f'{name}.yaml'
        path.write_text(yaml.safe_dump(tree, allow_unicode=True), encoding='utf-8')
        return path


class TestDescription(ModelFolder):
    """One description file."""

    def test_good_file(self):
        spec = load_spec(self.write())
        self.assertEqual((spec.name, spec.task, spec.input_width, spec.input_height),
                         ('pipe', TASK_PIPELINE, 640, 448))
        self.assertEqual(spec.checkpoint_file, self.folder / 'pipe.onnx')
        self.assertEqual((spec.scale, spec.mean, spec.std),
                         (255.0, (0.5, 0.5, 0.5), (0.25, 0.25, 0.25)))
        self.assertEqual(spec.class_names, ('background', 'pipeline'))

    def test_example_in_the_readme(self):
        text = README.read_text(encoding='utf-8')
        example = re.search(r'```yaml\n(.*?)```', text, re.DOTALL).group(1)
        (self.folder / 'pipe_seg_v1.onnx').write_bytes(CONTENT)
        path = self.folder / 'pipe_seg_v1.yaml'
        path.write_text(example, encoding='utf-8')
        self.assertEqual(load_spec(path).input_width, 640)

    def assert_mistake(self, text, **changes):
        with self.assertRaises(ModelFileError) as caught:
            load_spec(self.write(**changes))
        self.assertIn(text, str(caught.exception))

    def test_every_group_is_required(self):
        for name in ('checkpoint', 'input', 'normalisation', 'output'):
            with self.subTest(name=name):
                self.assert_mistake(f'group "{name}" is missing', **{name: None})
        for name in ('task', 'architecture', 'checkpoint__format', 'input__layout',
                     'output__postprocessing'):
            with self.subTest(name=name):
                self.assert_mistake(f'"{name.replace("__", ".")}" must be a text', **{name: None})

    def test_values(self):
        for text, changes in (
                ('"task" is "segmentation"', {'task': 'segmentation'}),
                ('"input.width" must be', {'input__width': 0}),
                ('"input.height" must be', {'input__height': '448'}),
                ('"input.channels" is "RGB"', {'input__channels': 'RGB'}),
                ('must be 3 numbers', {'normalisation__mean': [0.5]}),
                ('must be 3 positive numbers', {'normalisation__std': [0.2, 0.2, 0.0]}),
                ('must be 1 positive numbers', {'normalisation__scale': -1.0}),
                ('list of different names', {'classes': ['pipeline', 'pipeline']}),
                ('must contain pipeline', {'classes': ['background', 'pipe']}),
                ('"output.format" is "yolo_raw"', {'output__format': 'yolo_raw'})):
            with self.subTest(text=text):
                self.assert_mistake(text, **changes)

    def test_misspelled_name(self):
        self.assert_mistake('did you mean "normalisation"', normalization={'scale': 1.0})

    def test_grey_input_has_one_channel(self):
        spec = load_spec(self.write(input__channels='gray', normalisation__mean=[0.5],
                                    normalisation__std=[0.5]))
        self.assertEqual(spec.mean, (0.5,))

    def test_checkpoint(self):
        self.assert_mistake('is not in the folder', network=None)
        self.assert_mistake('must end with .onnx', checkpoint__file='pipe.pt')
        (self.folder / 'empty.onnx').write_bytes(b'')
        self.assert_mistake('is empty', checkpoint__file='empty.onnx')

    def test_checksum(self):
        good = hashlib.sha256(CONTENT).hexdigest()
        load_spec(self.write(checkpoint__sha256=good.upper()))
        self.assert_mistake('sha256', checkpoint__sha256='0' * 64)

    def test_state_dict_needs_the_code_of_the_network(self):
        changes = {'network': 'pipe.pth', 'checkpoint__format': 'torch_state_dict',
                   'checkpoint__file': 'pipe.pth'}
        self.assert_mistake('"checkpoint.architecture_code" must be a text', **changes)
        self.assert_mistake('module:Class', checkpoint__architecture_code='nets.unet', **changes)
        spec = load_spec(self.write(checkpoint__architecture_code='nets.unet:UNet', **changes))
        self.assertEqual(spec.architecture_code, 'nets.unet:UNet')

    def test_enhancement_model_has_no_classes(self):
        changes = {'task': 'image_enhancement', 'output__format': 'image_0_to_1'}
        self.assert_mistake('makes no sense', **changes)
        spec = load_spec(self.write(classes=None, **changes))
        self.assertEqual((spec.task, spec.class_names), (TASK_ENHANCEMENT, ()))

    def test_all_mistakes_at_once(self):
        with self.assertRaises(ModelFileError) as caught:
            load_spec(self.write(task=None, input__width=-5, classes=[]))
        for text in ('"task"', '"input.width"', '"classes"'):
            self.assertIn(text, str(caught.exception))

    def test_files_that_are_no_description(self):
        for content in (b'', b'just text', b'- 1\n- 2\n', b'a: [1, 2', b'\xff\xfe\x00'):
            path = self.folder / 'broken.yaml'
            path.write_bytes(content)
            with self.subTest(content=content), self.assertRaises(ModelFileError):
                load_spec(path)


class TestRegistry(ModelFolder):
    """The folder as a whole."""

    def test_empty_and_missing_folder(self):
        for folder in (self.folder, self.folder / 'missing'):
            registry = ModelRegistry(folder)
            for task in (TASK_ENHANCEMENT, TASK_PIPELINE, TASK_DEFECTS):
                spec, reason = registry.select(task)
                self.assertIsNone(spec)
                self.assertIn(NOT_LOADED, reason)

    def test_readme_and_hidden_files_are_no_models(self):
        (self.folder / 'README.md').write_text('text', encoding='utf-8')
        (self.folder / '.gitkeep').write_bytes(b'')
        registry = ModelRegistry(self.folder)
        self.assertEqual((registry.specs, registry.problems), ({}, []))

    def test_only_model_is_selected(self):
        self.write()
        registry = ModelRegistry(self.folder)
        spec, reason = registry.select(TASK_PIPELINE)
        self.assertEqual((spec.name, reason), ('pipe', ''))
        self.assertIsNone(registry.select(TASK_DEFECTS)[0])

    def test_choice_between_two(self):
        self.write('first')
        self.write('second')
        registry = ModelRegistry(self.folder)
        spec, reason = registry.select(TASK_PIPELINE)
        self.assertIsNone(spec)
        self.assertIn('choose one of first, second', reason)
        self.assertEqual(registry.select(TASK_PIPELINE, 'second')[0].name, 'second')
        self.assertIn('no usable model "third"', registry.select(TASK_PIPELINE, 'third')[1])
        self.assertIn('not for defect_detection', registry.select(TASK_DEFECTS, 'first')[1])

    def test_bad_files_do_not_hide_good_ones(self):
        self.write('good')
        self.write('bad', task='nonsense')
        (self.folder / 'lonely.onnx').write_bytes(CONTENT)
        registry = ModelRegistry(self.folder)
        self.assertEqual(list(registry.specs), ['good'])
        self.assertEqual(len(registry.problems), 2)
        self.assertIn('bad.yaml', registry.problems[0])
        self.assertIn('lonely.yaml is missing', registry.problems[1])


if __name__ == '__main__':
    unittest.main()
