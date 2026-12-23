"""From the label pass of the simulator to binary masks and LabelMe polygons.

Mask rule.  The label pass is rendered k x k finer than the image (k = 3).  A pixel belongs to a
class when at least one of its k * k samples shows an object of that class, i.e. when the measured
coverage is at least 1 / k^2.  Classes overlap: every crack and corrosion pixel is also pipeline.

Polygon rule.  Outlines are traced on the mask enlarged four times, so a polygon runs 1/8 px inside
the edge of its own pixels.  A line of single pixels therefore becomes a closed polygon 3/4 px wide
instead of a degenerate back-and-forth line, no vertex leaves the mask, and the converter of
LabelMe (which truncates coordinates to pixel numbers) gives back exactly the same mask.  Every
8-connected island is one polygon.  A hole is joined to the outline by a cut of zero width, because
LabelMe has no holes.  Long smooth outlines are simplified as long as the raster keeps the
requested agreement with the mask.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .dataset_common import CLASSES, DEFECT_CLASSES

LABELME_VERSION = "5.5.0"
PIPELINE_PREFIXES = ("pipe_section_", "pipe_elbow_", "pipe_weld_", "pipe_joint_", "pipe_patch_",
                     "stain_", "crack_", "corrosion_")
OUTLINE_SCALE = 4
TOLERANCES = (1.0, 0.75, 0.5, 0.35)     # px, tried from coarse to fine
MIN_HOLE_AREA = 4                       # px, smaller holes of large islands (above LARGE_ISLAND)
LARGE_ISLAND = 2000                     # px, are left out of the polygon, but not out of the mask
PARTICLE_ID = 65534                     # value of a marine snow flake in the segmentation camera


# ------------------------------------------------------------------------------------ classes
def classes_of(name):
    """Semantic classes of a scenario entity, for example ("pipeline", "crack")."""
    if not name.startswith(PIPELINE_PREFIXES):
        return ()
    for label in DEFECT_CLASSES:
        if name.startswith(label + "_"):
            return ("pipeline", label)
    return ("pipeline",)


def class_table(objects):
    """Lookup table id -> bit mask of classes (bit i = CLASSES[i]) for a 16-bit label image."""
    table = np.zeros(65536, dtype=np.uint8)
    for number, name in objects.items():
        for label in classes_of(name):
            table[int(number)] |= 1 << CLASSES.index(label)
    return table


@dataclass
class DefectRegion:
    """Visible pixels of one defect instance."""

    name: str
    label: str
    mask: np.ndarray       # bool, image size
    samples: int           # label pass samples that show the defect
    truncated: bool        # touches the border of the picture
    centre: tuple = None   # mean position of these samples in pixels

    @property
    def pixels(self):
        """Number of mask pixels."""
        return int(np.count_nonzero(self.mask))


def reduce_any(fine, factor):
    """Block-wise logical OR: (h * k, w * k) bool to (h, w) bool."""
    height, width = fine.shape
    if height % factor or width % factor:
        raise ValueError(f"label image {width} x {height} is not a multiple of {factor}")
    blocks = fine.reshape(height // factor, factor, width // factor, factor)
    return blocks.any(axis=(1, 3))


def class_masks(ids, objects, factor):
    """Masks (bool, image size) of the three classes from the fine label image."""
    bits = class_table(objects)[ids]
    return {label: reduce_any((bits >> i & 1).astype(bool), factor) for i, label in enumerate(CLASSES)}


def defect_regions(ids, objects, factor):
    """One DefectRegion per visible crack or corrosion instance, sorted by name."""
    height, width = ids.shape[0] // factor, ids.shape[1] // factor
    present, counts = np.unique(ids, return_counts=True)
    merged = {}
    for number, count in zip(present.tolist(), counts.tolist()):
        name = objects.get(number, "")
        label = classes_of(name)[-1:] if name else ()
        if not label or label[0] not in DEFECT_CLASSES:
            continue
        fine = ids == number
        rows, columns = np.flatnonzero(fine.any(1)), np.flatnonzero(fine.any(0))
        r0, r1 = rows[0] // factor, rows[-1] // factor + 1
        c0, c1 = columns[0] // factor, columns[-1] // factor + 1
        part = fine[r0 * factor:r1 * factor, c0 * factor:c1 * factor]
        mask = np.zeros((height, width), dtype=bool)
        mask[r0:r1, c0:c1] = reduce_any(part, factor)
        edge = r0 == 0 or c0 == 0 or r1 == height or c1 == width
        centre = (c0 + float(part.sum(0) @ (np.arange(part.shape[1]) + 0.5)) / (count * factor),
                  r0 + float(part.sum(1) @ (np.arange(part.shape[0]) + 0.5)) / (count * factor))
        if name in merged:
            old = merged[name]
            total = old.samples + count
            centre = tuple((a * old.samples + b * count) / total for a, b in zip(old.centre, centre))
            mask, count, edge = old.mask | mask, total, old.truncated or edge
        merged[name] = DefectRegion(name, label[0], mask, count, edge, centre)
    return [merged[name] for name in sorted(merged)]


# ------------------------------------------------------------------------------------ polygons
def labelme_raster(points, height, width):
    """Mask of one polygon exactly as ``labelme.utils.shape_to_mask`` computes it."""
    image = Image.new("L", (width, height), 0)
    ImageDraw.Draw(image).polygon([(float(x), float(y)) for x, y in points], outline=1, fill=1)
    return np.asarray(image).astype(bool)


def polygon_area(points):
    """Unsigned area of a polygon in square pixels."""
    p = np.asarray(points, dtype=float)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def iou(a, b):
    """Intersection over union of two masks; two empty masks agree completely."""
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else 1.0


def _join_holes(outline, holes):
    """One closed ring from an outline and its holes; the nearest hole is connected first."""
    ring = np.asarray(outline, dtype=np.float64)
    waiting = []
    for hole in holes:
        hole = np.asarray(hole, dtype=np.float64)
        waiting.append([*_nearest(ring, hole), hole])
    while waiting:
        waiting.sort(key=lambda item: item[0])
        _, point, corner, hole = waiting.pop(0)
        i = int(np.flatnonzero((ring == point).all(1))[0])
        turned = np.roll(hole, -corner, axis=0)
        added = np.vstack([turned, turned[:1]])
        ring = np.vstack([ring[:i + 1], added, ring[i:]])
        for item in waiting:
            distance, point, corner = _nearest(added, item[3])
            if distance < item[0]:
                item[0], item[1], item[2] = distance, point, corner
    return ring


def _nearest(ring, hole):
    """Smallest squared distance between vertices, the ring vertex, and the hole index."""
    best = (math.inf, None, 0)
    for start in range(0, len(ring), 512):
        part = ring[start:start + 512]
        distance = ((part[:, None, :] - hole[None, :, :]) ** 2).sum(2)
        k = int(distance.argmin())
        i, j = divmod(k, len(hole))
        if distance[i, j] < best[0]:
            best = (float(distance[i, j]), part[i].copy(), j)
    return best


def _islands(mask):
    """Outline and holes (integer coordinates on the enlarged mask) of every island."""
    rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if not len(rows):
        return []
    r0, c0 = int(rows[0]), int(columns[0])
    crop = mask[r0:rows[-1] + 1, c0:columns[-1] + 1].astype(np.uint8)
    big = np.repeat(np.repeat(crop, OUTLINE_SCALE, axis=0), OUTLINE_SCALE, axis=1)
    contours, tree = cv2.findContours(big, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE,
                                      offset=(c0 * OUTLINE_SCALE, r0 * OUTLINE_SCALE))
    islands = []
    for k, contour in enumerate(contours):
        if tree[0][k][3] >= 0:
            continue
        holes, child = [], tree[0][k][2]
        large = cv2.contourArea(contour) >= LARGE_ISLAND * OUTLINE_SCALE ** 2
        while child >= 0:
            if not large or cv2.contourArea(contours[child]) >= MIN_HOLE_AREA * OUTLINE_SCALE ** 2:
                holes.append(contours[child])
            child = tree[0][child][0]
        islands.append((contour, holes))
    return islands


def _assemble(contour, holes, tolerance):
    """Ring in pixel coordinates, simplified by `tolerance` pixels (0 = exact)."""
    def reduced(curve):
        if tolerance > 0.0:
            simple = cv2.approxPolyDP(curve, tolerance * OUTLINE_SCALE, True)
            if len(simple) >= 3:
                curve = simple
        return curve[:, 0, :]

    ring = reduced(contour)
    if holes:
        ring = _join_holes(ring, [reduced(hole) for hole in holes])
    return (np.asarray(ring, dtype=np.float64) + 0.5) / OUTLINE_SCALE


def mask_polygons(mask, agreement=0.99):
    """Polygons (N x 2 arrays, pixel coordinates) that reproduce a mask.

    `agreement` is the smallest intersection over union accepted for a simplified outline, checked
    for every island.  Small or thin islands normally keep their exact outline.
    """
    out = []
    for contour, holes in _islands(np.asarray(mask, dtype=bool)):
        exact = _assemble(contour, holes, 0.0)
        low = np.floor(exact.min(0)).astype(int)
        size = np.floor(exact.max(0)).astype(int) - low + 1
        target = labelme_raster(exact - low, size[1], size[0])
        best = exact
        if agreement < 1.0:
            for tolerance in TOLERANCES:
                trial = _assemble(contour, holes, tolerance)
                if len(trial) >= 3 and polygon_area(trial) > 0.0 and \
                        iou(labelme_raster(trial - low, size[1], size[0]), target) >= agreement:
                    best = trial
                    break
        out.append(best)
    out.sort(key=lambda ring: -polygon_area(ring))
    return out


def polygons_raster(polygons, height, width):
    """Union of the rasters of several polygons."""
    mask = np.zeros((height, width), dtype=bool)
    for ring in polygons:
        mask |= labelme_raster(ring, height, width)
    return mask


# ------------------------------------------------------------------------------------ LabelMe
def shape(label, points, group_id, description=""):
    """One LabelMe polygon."""
    return {"label": label, "points": [[round(float(x), 3), round(float(y), 3)] for x, y in points],
            "group_id": group_id, "description": description, "shape_type": "polygon", "flags": {}}


def labelme_document(shapes, image_path, width, height):
    """LabelMe file content; the image is referenced, not embedded."""
    return {"version": LABELME_VERSION, "flags": {}, "shapes": shapes, "imagePath": image_path,
            "imageData": None, "imageHeight": int(height), "imageWidth": int(width)}


def annotate(masks, regions, image_path, agreement=0.99, pipeline_agreement=0.995):
    """LabelMe document of one sample and the agreement between its polygons and the masks.

    Pipeline polygons use group 0; every defect instance has its own group and its name in the
    description.  Islands of one defect share the group.
    """
    height, width = masks["pipeline"].shape
    rasters = {}
    rings = mask_polygons(masks["pipeline"], pipeline_agreement)
    shapes = [shape("pipeline", ring, 0, "pipeline") for ring in rings]
    rasters["pipeline"] = polygons_raster(rings, height, width)
    order = sorted(regions, key=lambda region: (DEFECT_CLASSES[::-1].index(region.label), region.name))
    for label in DEFECT_CLASSES:
        rasters[label] = np.zeros((height, width), dtype=bool)
    for group, region in enumerate(order, start=1):
        rings = mask_polygons(region.mask, agreement)
        shapes += [shape(region.label, ring, group, region.name) for ring in rings]
        rasters[region.label] |= polygons_raster(rings, height, width)
    scores = {label: iou(rasters[label], masks[label]) if masks[label].any() or rasters[label].any()
              else None for label in CLASSES}
    return labelme_document(shapes, image_path, width, height), scores


def document_masks(document):
    """Class masks (bool) drawn from the polygons of a LabelMe document."""
    height, width = document["imageHeight"], document["imageWidth"]
    masks = {label: np.zeros((height, width), dtype=bool) for label in CLASSES}
    for item in document["shapes"]:
        masks[item["label"]] |= labelme_raster(item["points"], height, width)
    return masks


def check_document(document, width=None, height=None, image_path=None):
    """Problems of a LabelMe document; follows the checks of the LabelMe loader and the project rules."""
    out = []
    if not isinstance(document, dict):
        return ["the file does not contain an object"]
    for key, kind in (("version", str), ("flags", dict), ("shapes", list), ("imagePath", str),
                      ("imageHeight", int), ("imageWidth", int)):
        if key not in document:
            out.append(f"'{key}' is missing")
        elif not isinstance(document[key], kind) or isinstance(document[key], bool):
            out.append(f"'{key}' has the wrong type")
    if out:
        return out
    if document.get("imageData", "missing") is not None:
        out.append("'imageData' must be null")
    if "\\" in document["imagePath"]:
        out.append("'imagePath' must use forward slashes")
    if image_path is not None and document["imagePath"] != image_path:
        out.append(f"'imagePath' is {document['imagePath']}, expected {image_path}")
    out += _flag_errors(document["flags"], "flags")
    w, h = document["imageWidth"], document["imageHeight"]
    if width is not None and (w, h) != (width, height):
        out.append(f"image size {w} x {h}, expected {width} x {height}")
    for i, item in enumerate(document["shapes"]):
        out += [f"shape {i}: {text}" for text in _shape_errors(item, w, h)]
    return out


def _flag_errors(flags, where):
    if not isinstance(flags, dict):
        return [f"{where} must be an object"]
    return [f"{where}: '{k}' must be true or false" for k, v in flags.items() if not isinstance(v, bool)]


def _shape_errors(item, width, height):
    if not isinstance(item, dict):
        return ["not an object"]
    out = []
    if item.get("label") not in CLASSES:
        out.append(f"unknown label {item.get('label')!r}")
    if item.get("shape_type") != "polygon":
        out.append(f"shape_type is {item.get('shape_type')!r}, expected 'polygon'")
    group = item.get("group_id", "missing")
    if group is not None and (isinstance(group, bool) or not isinstance(group, int)):
        out.append("group_id must be an integer or null")
    if not isinstance(item.get("description", ""), (str, type(None))):
        out.append("description must be text")
    out += _flag_errors(item.get("flags"), "flags")
    points = item.get("points")
    if not isinstance(points, list) or not all(
            isinstance(p, list) and len(p) == 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                    for v in p) for p in points):
        return out + ["points must be a list of [x, y] numbers"]
    if len({tuple(p) for p in points}) < 3:
        return out + ["fewer than 3 distinct points"]
    if polygon_area(points) <= 0.0:
        out.append("the polygon has no area")
    if any(not (0.0 <= x <= width and 0.0 <= y <= height) for x, y in points):
        out.append("a point lies outside the image")
    return out
