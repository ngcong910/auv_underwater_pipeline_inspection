"""Checks behind validate_dataset.py: files, labels, alignment of the pairs, duplicates, leakage."""

import math
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from . import dataset_labels as labels
from . import dataset_schema, dataset_splits
from .dataset_common import CLASSES, SPLITS, DatasetError, luminance, read_json, read_png

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_SHIFT_PX = 1.0              # largest accepted shift between the pictures of a pair
MIN_PEAK = 12.0                 # correlation peak / noise needed to trust a measured shift
MIN_IOU = {"pipeline": 0.98, "crack": 0.95, "corrosion": 0.97}
MAX_POSE_ERROR_M, MAX_POSE_ERROR_DEG = 1e-3, 0.01
MAX_RADIUS_ERROR_MM = 5.0
MAX_LABEL_OFFSET_PX = 0.5
MAX_BLOCK_RATIO = 1.3           # stronger 8 x 8 grid than this means JPEG compression


@dataclass
class SampleResult:
    """Findings of one sample and the numbers needed for the checks over the whole dataset."""

    sample: str
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    metadata: dict = None
    shift: tuple = None            # dx, dy, peak ratio
    reference_hash: int = None
    thumbnail: np.ndarray = None
    detail: np.ndarray = None
    iou: dict = None


# ------------------------------------------------------------------------------------ pictures
def png_problems(path, mode, size):
    """Problems of one PNG file: existence, signature, colour mode and size."""
    if not path.is_file():
        return [f"{path.parent.name}/{path.name} is missing"]
    with open(path, "rb") as stream:
        if stream.read(8) != PNG_SIGNATURE:
            return [f"{path.parent.name}/{path.name} is not a PNG file"]
    try:
        with Image.open(path) as image:
            image.load()
            found, dimensions = image.mode, image.size
    except (OSError, SyntaxError, ValueError) as error:
        return [f"{path.parent.name}/{path.name} is damaged: {error}"]
    out = []
    if found != mode:
        out.append(f"{path.parent.name}/{path.name}: mode {found}, expected {mode}")
    if size and dimensions != tuple(size):
        out.append(f"{path.parent.name}/{path.name}: size {dimensions[0]} x {dimensions[1]}, expected "
                   f"{size[0]} x {size[1]}")
    return out


def block_artefacts(image):
    """Strength of the 8 x 8 grid a JPEG leaves behind (about 1 for a lossless picture)."""
    grey = np.asarray(image, dtype=np.float32).mean(2)
    out = []
    for step in (np.abs(np.diff(grey, axis=1)), np.abs(np.diff(grey, axis=0)).T):
        columns = step.mean(0)
        phase = np.array([columns[k::8].mean() for k in range(8)])
        others = np.delete(phase, 7)
        out.append(phase[7] / max(float(np.median(others)), 1e-6))
    return float(min(out))


def _texture_directions(image, weight):
    """Directions of the fine brightness gradients as complex numbers, weighted per pixel."""
    grey = cv2.GaussianBlur(np.log(luminance(image) + 0.002), (0, 0), 1.2)
    gx, gy = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)
    gx, gy = gx - cv2.GaussianBlur(gx, (0, 0), 8.0), gy - cv2.GaussianBlur(gy, (0, 0), 8.0)
    return np.where(weight > 0.0, (gx + 1j * gy) / np.maximum(np.hypot(gx, gy), 1e-9) * weight, 0.0)


def pair_shift(reference, degraded, mask=None):
    """Shift between two pictures of the same scene under different light and water.

    Correlates the directions of the fine gradients; their size, and with it contrast and
    brightness, does not matter.  `mask` limits the comparison to the inside of the pipeline: the
    texture of the coating stays where it is, while the shading of sand ripples and the shadow
    edges really move when the light comes from another side.  Returns (dx, dy, peak / noise); the
    shift only means something when the last number is large.
    """
    height, width = reference.shape[:2]
    weight = np.ones((height, width), dtype=np.uint8) if mask is None else mask.astype(np.uint8)
    weight[:6], weight[-6:], weight[:, :6], weight[:, -6:] = 0, 0, 0, 0
    weight = cv2.erode(weight, np.ones((13, 13), np.uint8), borderValue=0)
    if np.count_nonzero(weight) < 0.005 * weight.size:
        return 0.0, 0.0, 0.0
    weight = cv2.GaussianBlur(weight.astype(np.float32), (0, 0), 3.0) * weight
    first, second = (np.fft.fft2(_texture_directions(image, weight)) for image in (reference, degraded))
    surface = np.real(np.fft.ifft2(second * np.conj(first)))
    span = 24
    steps = np.arange(-span, span + 1)
    near = surface[np.ix_(steps % height, steps % width)]
    i, j = np.unravel_index(int(near.argmax()), near.shape)
    ring = near.copy()
    ring[max(i - 5, 0):i + 6, max(j - 5, 0):j + 6] = np.nan
    ratio = float((near[i, j] - np.nanmean(ring)) / max(float(np.nanstd(ring)), 1e-9))
    if not (0 < i < 2 * span and 0 < j < 2 * span):
        return float(j - span), float(i - span), ratio

    def fine(a, b, c):
        bottom = a - 2.0 * b + c
        return 0.5 * (a - c) / bottom if bottom < 0.0 else 0.0

    return (float(j - span + fine(near[i, j - 1], near[i, j], near[i, j + 1])),
            float(i - span + fine(near[i - 1, j], near[i, j], near[i + 1, j])), ratio)


def perceptual_hash(image):
    """64-bit hash of the coarse structure of a picture (DCT, median threshold)."""
    grey = cv2.resize(np.sqrt(luminance(image)), (32, 32), interpolation=cv2.INTER_AREA)
    low = cv2.dct(grey.astype(np.float32))[:8, :8].ravel()
    bits = low > np.median(low[1:])
    return int(sum(1 << k for k, bit in enumerate(bits) if bit))


def thumbnail(image, width=48):
    """Small normalised grey picture used to confirm a suspected duplicate."""
    height = int(round(image.shape[0] * width / image.shape[1]))
    grey = cv2.resize(np.sqrt(luminance(image)), (width, height), interpolation=cv2.INTER_AREA)
    grey = grey - grey.mean()
    return (grey / max(float(np.linalg.norm(grey)), 1e-6)).astype(np.float32)


def detail_picture(image, width=150):
    """Small picture of the surface detail: slow brightness changes removed, contrast evened out."""
    height = int(round(image.shape[0] * width / image.shape[1]))
    grey = cv2.resize(np.sqrt(luminance(image)), (width, height),
                      interpolation=cv2.INTER_AREA).astype(np.float32)
    detail = grey - cv2.GaussianBlur(grey, (0, 0), 4.0)
    contrast = np.sqrt(cv2.GaussianBlur(detail * detail, (0, 0), 8.0))
    return (detail / (contrast + 0.02 * float(grey.mean()) + 1e-6)).astype(np.float32)


def detail_match(first, second, reach=9):
    """Best correlation of two detail pictures when one may be moved by up to 6 % of the width."""
    centre = second[reach:-reach, reach:-reach]
    return float(cv2.matchTemplate(first, centre, cv2.TM_CCOEFF_NORMED).max())


def near_duplicates(results, max_bits=6, min_correlation=0.985, min_detail=0.55):
    """Pairs of samples whose reference pictures are practically the same.

    Hash and thumbnail find candidates.  Two pictures of bare sand agree there wherever they were
    taken, because both show only the light of the lamps, so the surface detail has to agree too.
    In the 400-sample pilot the same view moved by 18 pixels gives at least 0.62, and views of
    different places give at most 0.53.
    """
    items = [r for r in results if r.reference_hash is not None]
    out = []
    if len(items) < 2:
        return out
    codes = np.array([r.reference_hash for r in items], dtype=np.uint64)
    table = np.stack([r.thumbnail.ravel() for r in items])
    for i in range(len(items) - 1):
        other = codes[i + 1:] ^ codes[i]
        bits = np.unpackbits(other.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
        for j in np.flatnonzero(bits <= max_bits):
            correlation = float(table[i] @ table[i + 1 + j])
            if correlation >= min_correlation \
                    and detail_match(items[i].detail, items[i + 1 + j].detail) >= min_detail:
                out.append((items[i].sample, items[i + 1 + j].sample, int(bits[j]), round(correlation, 4)))
    return out


# ------------------------------------------------------------------------------------ one sample
def check_sample(layout, sample, schema, labelme=False):
    """All checks that need only one sample."""
    result = SampleResult(sample)
    say = result.errors.append
    if not layout.metadata(sample).is_file():
        say("metadata is missing")
        return result
    try:
        metadata = read_json(layout.metadata(sample))
    except DatasetError as error:
        say(str(error))
        return result
    problems = dataset_schema.errors(metadata, schema)
    if problems:
        result.errors += [f"metadata {text}" for text in problems[:8]]
        return result
    result.metadata = metadata
    size = (metadata["images"]["width"], metadata["images"]["height"])
    before = len(result.errors)
    for kind in ("degraded", "reference"):
        result.errors += png_problems(getattr(layout, kind)(sample), "RGB", size)
    for name in CLASSES:
        result.errors += png_problems(layout.mask(sample, name), "L", size)
    if not layout.annotation(sample).is_file():
        say("annotation is missing")
    if len(result.errors) > before:
        return result
    _check_metadata(result, sample)
    masks = _check_labels(result, layout, sample, size, labelme)
    _check_pictures(result, layout, sample, masks)
    return result


def _check_metadata(result, sample):
    metadata, say = result.metadata, result.errors.append
    if metadata["sample_id"] != sample:
        say(f"metadata belongs to sample {metadata['sample_id']}")
    if metadata["images"]["degraded"] != f"degraded/{sample}.png" \
            or metadata["images"]["reference"] != f"reference/{sample}.png":
        say("metadata names other image files")
    checks = metadata["checks"]
    if checks["camera_position_error_m"] > MAX_POSE_ERROR_M \
            or checks["camera_rotation_error_deg"] > MAX_POSE_ERROR_DEG:
        say("the camera was not at the requested pose")
    if checks["pair_position_difference_m"] > 1e-6 or checks["pair_rotation_difference"] > 1e-6:
        say("the two pictures of the pair have different camera poses")
    radius = checks["pipe_radius_error_mm"]
    if radius is not None and radius > MAX_RADIUS_ERROR_MM:
        say(f"depth, camera pose and pipe geometry disagree by {radius:.1f} mm")
    offset = checks["label_offset_px"]
    if offset is not None and offset > MAX_LABEL_OFFSET_PX:
        say(f"a defect label lies {offset:.2f} px away from the projected defect")
    rotation = np.array(metadata["camera"]["rotation_camera_to_world"]).reshape(3, 3)
    if np.abs(rotation @ rotation.T - np.eye(3)).max() > 1e-5 or np.linalg.det(rotation) < 0.0:
        say("the camera matrix is not a rotation")
    focal = 0.5 * metadata["camera"]["width"] / math.tan(0.5 * math.radians(metadata["camera"]["hfov_deg"]))
    if abs(focal - metadata["camera"]["fx"]) > 1e-3 or abs(focal - metadata["camera"]["fy"]) > 1e-3:
        say("focal length and field of view do not agree")
    for kind in ("degraded", "reference"):
        if metadata[kind]["converged"] is False:
            result.warnings.append(f"the {kind} picture had not settled completely")
    if metadata["degradation"]["synthetic"] and "synthetic_info" not in metadata["degradation"]:
        say("synthetic degradation is not documented")


def _check_labels(result, layout, sample, size, labelme):
    metadata, say = result.metadata, result.errors.append
    masks = {}
    for name in CLASSES:
        mask = read_png(layout.mask(sample, name))
        values = np.unique(mask)
        if not set(values.tolist()) <= {0, 255}:
            say(f"mask {name} contains other values than 0 and 255")
        masks[name] = mask > 0
    defect = masks["crack"] | masks["corrosion"]
    if (defect & ~masks["pipeline"]).any():
        say("defect pixels outside the pipeline mask")
    if metadata["pipeline"]["pixels"] != np.count_nonzero(masks["pipeline"]):
        say("the pipeline mask does not have the number of pixels in the metadata")
    try:
        document = read_json(layout.annotation(sample))
    except DatasetError as error:
        say(str(error))
        return masks
    problems = labels.check_document(document, *size, image_path=f"../degraded/{sample}.png")
    result.errors += [f"annotation: {text}" for text in problems[:8]]
    if problems:
        return masks
    if labelme:
        text = labelme_problem(layout.annotation(sample))
        if text:
            say(f"annotation cannot be opened by labelme: {text}")
    drawn = labels.document_masks(document)
    result.iou = {}
    for name in CLASSES:
        if not masks[name].any() and not drawn[name].any():
            continue
        result.iou[name] = labels.iou(drawn[name], masks[name])
        if result.iou[name] < MIN_IOU[name]:
            say(f"polygons and mask of {name} agree only by {result.iou[name]:.3f}")
    listed = {d["id"]: d for d in metadata["defects"]}
    described = {s["description"]: s for s in document["shapes"] if s["label"] != "pipeline"}
    if set(listed) != set(described):
        say("annotation and metadata list different defects: "
            + ", ".join(sorted(set(listed) ^ set(described))))
    for name, item in described.items():
        if name in listed and (item["group_id"], item["label"]) != (listed[name]["group_id"], listed[name]["class"]):
            say(f"group or class of {name} differs between annotation and metadata")
    return masks


def _check_pictures(result, layout, sample, masks):
    degraded, reference = (read_png(getattr(layout, kind)(sample), "RGB") for kind in ("degraded", "reference"))
    if np.array_equal(degraded, reference):
        result.errors.append("degraded and reference picture are identical")
    for kind, image in (("degraded", degraded), ("reference", reference)):
        if image.max() <= 3:
            result.errors.append(f"the {kind} picture is black")
        elif float(image.std()) < 1.0:
            result.warnings.append(f"the {kind} picture is almost uniform")
        if block_artefacts(image) > MAX_BLOCK_RATIO:
            result.errors.append(f"the {kind} picture shows the 8 x 8 grid of JPEG compression")
    result.shift = pair_shift(reference, degraded, masks["pipeline"])
    dx, dy, peak = result.shift
    if peak >= MIN_PEAK and math.hypot(dx, dy) > MAX_SHIFT_PX:
        result.errors.append(f"the pictures of the pair are shifted by {math.hypot(dx, dy):.2f} px")
    result.reference_hash = perceptual_hash(reference)
    result.thumbnail = thumbnail(reference)
    result.detail = detail_picture(reference)


def _labelme_reader():
    """Function that opens a label file with the installed labelme package, None without one."""
    try:
        from labelme.label_file import LabelFile  # labelme 5
        return lambda path: LabelFile(path)
    except Exception:  # noqa: BLE001 - labelme pulls in a GUI toolkit that can fail in many ways
        pass
    try:
        from labelme._label_file import read_label_file  # tested with labelme 7.11
        return lambda path: read_label_file(filename=path)
    except Exception:  # noqa: BLE001
        return None


def labelme_available():
    """True when the labelme package can be used."""
    return _labelme_reader() is not None


def labelme_problem(path):
    """Open a file with labelme itself; returns an error text or None."""
    try:
        document = _labelme_reader()(str(path))
    except Exception as error:  # noqa: BLE001 - any failure means that the file is not usable
        return f"{type(error).__name__}: {error}"
    return None if document.shapes is not None else "no shapes"


# ------------------------------------------------------------------------------------ dataset
def read_splits(layout):
    """Content of splits/*.txt, or None when the dataset was not split yet."""
    if not all((layout.splits / f"{name}.txt").is_file() for name in SPLITS):
        return None
    return {name: (layout.splits / f"{name}.txt").read_text(encoding="utf-8").split() for name in SPLITS}


def leakage(assignment, results, duplicates):
    """Problems of the split files."""
    samples = [r.metadata for r in results if r.metadata]
    out = dataset_splits.overlaps(assignment, samples)
    owner = {sample: name for name, ids in assignment.items() for sample in ids}
    for a, b, *_ in duplicates:
        if a in owner and b in owner and owner[a] != owner[b]:
            out.append(f"near-duplicates {a} and {b} are in {owner[a]} and {owner[b]}")
    return out


def _spread(values):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(values):
        return None
    low, middle, high = np.percentile(values, (5, 50, 95))
    return {"p5": round(float(low), 4), "median": round(float(middle), 4), "p95": round(float(high), 4),
            "min": round(float(values.min()), 4), "max": round(float(values.max()), 4)}


def statistics(results):
    """Class, condition and quality statistics of the readable samples."""
    metadata = [r.metadata for r in results if r.metadata]
    defects = [d for m in metadata for d in m["defects"]]
    trusted = [r for r in results if r.shift and r.shift[2] >= MIN_PEAK]
    views = Counter((m["scene"]["id"], d["id"]) for m in metadata for d in m["defects"])
    return {
        "samples": len(metadata),
        "category": dict(sorted(Counter(m["capture"]["category"] for m in metadata).items())),
        "samples_with": {name: sum(any(d["class"] == name for d in m["defects"]) for m in metadata)
                         for name in ("crack", "corrosion")} | {
                             "pipeline": sum(m["pipeline"]["visible"] for m in metadata),
                             "no_defect": sum(not m["defects"] for m in metadata)},
        "defect_labels": {"crack": sum(d["class"] == "crack" for d in defects),
                          "corrosion": sum(d["class"] == "corrosion" for d in defects)},
        "defect_instances": len(views),
        "instances_seen_twice_or_more": sum(v >= 2 for v in views.values()),
        "subtypes": dict(sorted(Counter(d["subtype"] for d in defects).items())),
        "visibility": dict(sorted(Counter(d["visibility"] for d in defects).items())),
        "water": dict(sorted(Counter(m["degraded"]["water"]["profile"] for m in metadata).items())),
        "lighting": dict(sorted(Counter(m["degraded"]["lighting"]["profile"] for m in metadata).items())),
        "distance_m": _spread([m["pipeline"]["distance_m"] for m in metadata]),
        "incidence_deg": _spread([m["pipeline"]["incidence_deg"] for m in metadata]),
        "crack_width_px": _spread([d["mean_width_px"] for d in defects if d["class"] == "crack"]),
        "pair_shift_px": _spread([math.hypot(*r.shift[:2]) for r in trusted]),
        "pairs_with_measurable_shift": len(trusted),
        "pipe_radius_error_mm": _spread([m["checks"]["pipe_radius_error_mm"] for m in metadata]),
        "label_offset_px": _spread([m["checks"]["label_offset_px"] for m in metadata]),
        "polygon_mask_iou": {name: _spread([r.iou.get(name) for r in results if r.iou]) for name in CLASSES}}
