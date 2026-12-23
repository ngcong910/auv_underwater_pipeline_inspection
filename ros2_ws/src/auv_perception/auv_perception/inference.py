"""
Trained models: registry of the files (finished) and backend that runs them (SKELETON).

A model is a pair of files in the folder `weights`:

- the checkpoint, for example `pipe_seg_v1.onnx`, copied there by the student,
- its description `pipe_seg_v1.yaml` with architecture, checkpoint format, input, normalisation,
  classes, output and post-processing.

The registry only reads and checks the description.  It never runs a model and never invents a
result: as long as nothing usable is there, everything reports "no trained model loaded".
The format of the description file is explained in weights/README.md.
"""

from __future__ import annotations

from dataclasses import dataclass
import difflib
import hashlib
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

from auv_perception.interfaces import CameraFrame, InferenceResult
import yaml

TASK_ENHANCEMENT = 'image_enhancement'
TASK_PIPELINE = 'pipeline_segmentation'
TASK_DEFECTS = 'defect_detection'

_LABELS = ('segmentation_logits', 'segmentation_probabilities', 'segmentation_labels')
TASKS: Mapping[str, tuple[str, ...]] = {
    TASK_ENHANCEMENT: ('image_0_to_1', 'image_minus1_to_1', 'image_0_to_255'),
    TASK_PIPELINE: _LABELS,
    TASK_DEFECTS: _LABELS + ('boxes_xyxy_score_class', 'yolo_raw'),
}
"""What a model can be used for in perception_node -> known names for the output of its network.
Add a new name here together with the code in the backend that understands it."""

CLASS_PIPELINE = 'pipeline'
NEEDED_CLASSES: Mapping[str, tuple[str, ...]] = {
    TASK_PIPELINE: (CLASS_PIPELINE,),
    TASK_DEFECTS: ('crack', 'corrosion'),
}
"""Class names used in the whole project; a model must know at least one of them."""

STATE_DICT = 'torch_state_dict'
CHECKPOINT_FORMATS: Mapping[str, tuple[str, ...]] = {
    'onnx': ('.onnx',),
    'torchscript': ('.pt', '.pth', '.torchscript'),
    STATE_DICT: ('.pt', '.pth'),
    'tensorrt': ('.engine',),
    'tflite': ('.tflite',),
}
"""Checkpoint format -> endings of the file."""
MODEL_SUFFIXES = tuple(sorted({end for ends in CHECKPOINT_FORMATS.values() for end in ends}))
NOT_LOADED = 'no trained model loaded'


@dataclass(frozen=True)
class InferenceParameters:
    """Settings, ROS parameters `inference.*`."""

    enabled: bool = True
    """False = no model is loaded."""
    weights_dir: str = ''
    """Folder with the models; empty = `weights` in the installed package."""
    enhancement_model: str = ''
    """Name of the model that enhances the picture (without ending); empty = the only one."""
    pipeline_model: str = ''
    """Name of the model for the pipeline mask (without ending); empty = the only one there is."""
    defect_model: str = ''
    """Name of the model for the defects (without ending); empty = the only one there is."""
    device: str = 'cpu'
    """Where the backend shall compute, for example cpu or cuda."""


@dataclass(frozen=True)
class ModelSpec:
    """Checked description of one model."""

    name: str
    """Name of the description file without ending."""
    checkpoint_file: Path
    """Full path of the checkpoint."""
    checkpoint_format: str
    """One of CHECKPOINT_FORMATS."""
    architecture_code: str
    """`module:Class` that builds the network; only a state dict needs it, otherwise empty."""
    task: str
    """One of TASKS."""
    architecture: str
    """Name of the network architecture."""
    input_width: int
    """Width of the network input [px]."""
    input_height: int
    """Height of the network input [px]."""
    channels: str
    """Colour order of the input: rgb, bgr or gray."""
    layout: str
    """Order of the input axes: nchw or nhwc."""
    dtype: str
    """Number type of the input: float32, float16 or uint8."""
    scale: float
    """The pixel values 0 to 255 are divided by this number first."""
    mean: tuple[float, ...]
    """Then this mean is subtracted, one value per channel."""
    std: tuple[float, ...]
    """Then the result is divided by this standard deviation, one value per channel."""
    class_names: tuple[str, ...]
    """Names of the class indices 0, 1, 2, ...; empty for an enhancement model."""
    output_format: str
    """Meaning of the network output, one of the names in TASKS."""
    postprocessing: str
    """Steps from the network output to the result, in words."""


class ModelFileError(ValueError):
    """The description of a model or its checkpoint cannot be used."""


class _Reader:
    """Take values out of a description and collect all mistakes."""

    def __init__(self, tree: Any) -> None:
        """Start at the top level of the YAML file."""
        self.problems: list[str] = []
        self._tree: Mapping[str, Any] = tree if isinstance(tree, dict) else {}
        if not isinstance(tree, dict):
            self.problems.append('the file is empty or no list of "name: value" lines')

    def section(self, name: str) -> dict[str, Any]:
        """Return a group of values."""
        value = self._tree.get(name)
        if isinstance(value, dict):
            return value
        self.problems.append(f'group "{name}" is missing')
        return {}

    def unknown(self, where: str, group: Mapping[str, Any], known: Iterable[str]) -> None:
        """Report names that nobody reads: usually typing mistakes."""
        names = list(known)
        for name in group:
            if name not in names:
                near = difflib.get_close_matches(str(name), names, n=1)
                hint = f', did you mean "{near[0]}"?' if near else ''
                self.problems.append(f'unknown name "{where}{name}"{hint}')

    def text(self, where: str, group: Mapping[str, Any], name: str,
             choices: Iterable[str] = ()) -> str:
        """Return a text, one of the choices when there are any."""
        value, allowed = group.get(name), tuple(choices)
        if not isinstance(value, str) or not value.strip():
            self.problems.append(f'"{where}{name}" must be a text')
            return ''
        if allowed and value not in allowed:
            self.problems.append(f'"{where}{name}" is "{value}", known are {", ".join(allowed)}')
        return value

    def size(self, where: str, group: Mapping[str, Any], name: str) -> int:
        """Return a positive whole number."""
        value = group.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            self.problems.append(f'"{where}{name}" must be a positive whole number')
            return 0
        return value

    def numbers(self, where: str, group: Mapping[str, Any], name: str, count: int,
                positive: bool) -> tuple[float, ...]:
        """Return a list with one finite number per channel."""
        value = group.get(name)
        items = value if isinstance(value, list) else [value]
        good = len(items) == count and all(
            isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item)
            and (item > 0.0 or not positive) for item in items)
        if not good:
            kind = 'positive numbers' if positive else 'numbers'
            self.problems.append(f'"{where}{name}" must be {count} {kind}, one per channel')
            return ()
        return tuple(float(item) for item in items)

    def names(self, name: str) -> tuple[str, ...]:
        """Return a list of different texts."""
        value = self._tree.get(name)
        good = isinstance(value, list) and value and all(
            isinstance(item, str) and item for item in value)
        if not good or len(set(value)) != len(value):
            self.problems.append(f'"{name}" must be a list of different names')
            return ()
        return tuple(value)


def load_spec(path: Path) -> ModelSpec:
    """
    Read and check the description of one model.

    :param path: YAML file next to the checkpoint.
    :raises ModelFileError: with all mistakes; also when the checkpoint is missing or its
        checksum is wrong.
    """
    try:
        tree = yaml.safe_load(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise ModelFileError(f'{path.name}: cannot be read: {error}') from error
    read = _Reader(tree)
    top = tree if isinstance(tree, dict) else {}
    read.unknown('', top, ('task', 'architecture', 'checkpoint', 'input', 'normalisation',
                           'classes', 'output', 'notes'))
    task = read.text('', top, 'task', TASKS)
    architecture = read.text('', top, 'architecture')

    group = read.section('checkpoint')
    read.unknown('checkpoint.', group, ('file', 'format', 'architecture_code', 'sha256'))
    file_name = read.text('checkpoint.', group, 'file')
    checkpoint_format = read.text('checkpoint.', group, 'format', CHECKPOINT_FORMATS)
    architecture_code = ''
    if checkpoint_format == STATE_DICT or 'architecture_code' in group:
        # a state dict holds numbers only; without the code of the network it cannot run
        architecture_code = read.text('checkpoint.', group, 'architecture_code')
        if architecture_code and architecture_code.count(':') != 1:
            read.problems.append('"checkpoint.architecture_code" must look like module:Class')
    if file_name:
        read.problems += _check_checkpoint(path.parent / file_name, checkpoint_format,
                                           group.get('sha256'))

    group = read.section('input')
    read.unknown('input.', group, ('width', 'height', 'channels', 'layout', 'dtype'))
    width = read.size('input.', group, 'width')
    height = read.size('input.', group, 'height')
    channels = read.text('input.', group, 'channels', ('rgb', 'bgr', 'gray'))
    layout = read.text('input.', group, 'layout', ('nchw', 'nhwc'))
    dtype = read.text('input.', group, 'dtype', ('float32', 'float16', 'uint8'))

    count = 1 if channels == 'gray' else 3
    group = read.section('normalisation')
    read.unknown('normalisation.', group, ('scale', 'mean', 'std'))
    scale = read.numbers('normalisation.', group, 'scale', 1, positive=True)
    mean = read.numbers('normalisation.', group, 'mean', count, positive=False)
    std = read.numbers('normalisation.', group, 'std', count, positive=True)

    classes: tuple[str, ...] = ()
    if task != TASK_ENHANCEMENT:
        classes = read.names('classes')
        needed = NEEDED_CLASSES.get(task, ())
        if classes and needed and not set(needed) & set(classes):
            read.problems.append(f'"classes" must contain {" or ".join(needed)}')
    elif 'classes' in top:
        read.problems.append('"classes" makes no sense for an enhancement model')
    group = read.section('output')
    read.unknown('output.', group, ('format', 'postprocessing'))
    output_format = read.text('output.', group, 'format', TASKS.get(task, ()))
    postprocessing = read.text('output.', group, 'postprocessing')

    if read.problems:
        raise ModelFileError(f'{path.name}: ' + '; '.join(read.problems))
    return ModelSpec(
        name=path.stem, checkpoint_file=path.parent / file_name,
        checkpoint_format=checkpoint_format, architecture_code=architecture_code, task=task,
        architecture=architecture, input_width=width, input_height=height, channels=channels,
        layout=layout, dtype=dtype, scale=scale[0], mean=mean, std=std, class_names=classes,
        output_format=output_format, postprocessing=postprocessing)


def _check_checkpoint(path: Path, checkpoint_format: str, checksum: Any) -> list[str]:
    """Return the problems of the checkpoint file."""
    endings = CHECKPOINT_FORMATS.get(checkpoint_format, MODEL_SUFFIXES)
    if path.suffix.lower() not in endings:
        return [f'"checkpoint.file" of the format {checkpoint_format or "?"} must end with '
                f'{" or ".join(endings)}']
    if not path.is_file():
        return [f'checkpoint "{path.name}" is not in the folder']
    if path.stat().st_size == 0:
        return [f'checkpoint "{path.name}" is empty']
    if checksum is None:
        return []
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    if str(checksum).strip().lower() != digest.hexdigest():
        return [f'sha256 of "{path.name}" is {digest.hexdigest()}, not the one in the description']
    return []


class ModelRegistry:
    """Find and check the models in a folder."""

    def __init__(self, folder: Path) -> None:
        """
        Read all descriptions once.

        :param folder: folder with the models; it may be empty or missing.
        """
        self.folder = Path(folder)
        self.specs: dict[str, ModelSpec] = {}
        self.problems: list[str] = []
        self._scan()

    def _scan(self) -> None:
        """Read every description and report checkpoints without one."""
        if not self.folder.is_dir():
            self.problems.append(f'folder {self.folder} does not exist')
            return
        files = sorted(path for path in self.folder.iterdir() if path.is_file())
        described = set()
        for path in files:
            if path.suffix.lower() not in ('.yaml', '.yml'):
                continue
            described.add(path.stem)
            try:
                self.specs[path.stem] = load_spec(path)
            except ModelFileError as error:
                self.problems.append(str(error))
        used = {spec.checkpoint_file.name for spec in self.specs.values()}
        for path in files:
            if (path.suffix.lower() in MODEL_SUFFIXES and path.name not in used
                    and path.stem not in described):
                self.problems.append(f'{path.name}: description {path.stem}.yaml is missing')

    def select(self, task: str, name: str = '') -> tuple[ModelSpec | None, str]:
        """
        Choose the model for a task.

        :param task: one of TASKS.
        :param name: name of the wanted model; empty = the only one for this task.
        :return: the model and an empty text, or None and the reason.
        """
        if name:
            spec = self.specs.get(name)
            if spec is None:
                return None, f'{NOT_LOADED}: no usable model "{name}" in {self.folder}'
            if spec.task != task:
                return None, f'{NOT_LOADED}: model "{name}" is for {spec.task}, not for {task}'
            return spec, ''
        fitting = [spec for spec in self.specs.values() if spec.task == task]
        if len(fitting) == 1:
            return fitting[0], ''
        if fitting:
            names = ', '.join(spec.name for spec in fitting)
            return None, f'{NOT_LOADED}: choose one of {names} in the parameters inference.*'
        return None, f'{NOT_LOADED}: no model for {task} in {self.folder}'


class InferenceBackend:
    """
    Run one trained model.

    TODO(student): choose a library (for example ONNX Runtime or PyTorch), add it to package.xml
    and write both methods.  A correct implementation must handle

    - the input exactly as in training: size, colour order, scale, mean, standard deviation and
      axis order from the description,
    - a state dict, which holds only numbers and needs the code of the network,
    - the way back from the network size to the size of the picture that was given to `run`,
    - a device that is not there (no GPU, wrong driver): raise an exception with a clear text,
    - memory: the computer may have only 4 GB of graphics memory, shared with the simulator,
    - time: the first run is often much slower than the following ones,
    - results that come from the network only; when it fails, raise an exception.
    """

    def __init__(self, parameters: InferenceParameters) -> None:
        """
        Keep the settings.

        :param parameters: settings, among them the device.
        """
        self.parameters = parameters

    def load(self, spec: ModelSpec) -> None:
        """
        Load the network; called once when the node starts.

        :param spec: checked description of the model.
        """
        raise NotImplementedError('TODO(student): InferenceBackend.load')

    def run(self, frame: CameraFrame) -> InferenceResult:
        """
        Compute the result for one image.

        :param frame: preprocessed picture, RGB, uint8.
        :return: enhanced picture, label image or boxes, all in the pixels of this picture, and
            the confidence.  The node measures the time of every call and shows it in the status.
        """
        raise NotImplementedError('TODO(student): InferenceBackend.run')
