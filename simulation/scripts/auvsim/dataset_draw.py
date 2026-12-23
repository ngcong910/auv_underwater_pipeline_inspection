"""Pictures for people: label overlays and contact sheets."""

import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .dataset_common import CLASSES

COLOURS = {"pipeline": (64, 200, 255), "crack": (255, 60, 60), "corrosion": (255, 170, 0)}


def font(size):
    """Built-in font of Pillow at the wanted size (older versions only have one size)."""
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def draw_masks(image, masks, fill=0.25):
    """Tint the mask pixels and draw their outer border; thin cracks stay visible."""
    out = image.astype(np.float32)
    for label in CLASSES:
        mask = masks[label]
        if not mask.any():
            continue
        colour = np.array(COLOURS[label], dtype=np.float32)
        if label != "pipeline":
            out[mask] = (1.0 - fill) * out[mask] + fill * colour
        ring = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~mask
        out[ring] = 0.25 * out[ring] + 0.75 * colour
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_polygons(image, document, scale=1.0):
    """Draw the LabelMe polygons on a picture that was enlarged by `scale`."""
    canvas = Image.fromarray(image)
    pen = ImageDraw.Draw(canvas)
    for shape in document["shapes"]:
        points = [(x * scale, y * scale) for x, y in shape["points"]]
        pen.line(points + points[:1], fill=COLOURS[shape["label"]], width=1)
    return np.asarray(canvas)


def caption(image, lines, size=15, height=None):
    """Add a dark strip with text below a picture."""
    line_height = int(size * 1.35)
    strip = height if height is not None else line_height * max(len(lines), 1) + 6
    canvas = Image.new("RGB", (image.shape[1], image.shape[0] + strip), (16, 18, 22))
    canvas.paste(Image.fromarray(image), (0, 0))
    pen, face = ImageDraw.Draw(canvas), font(size)
    for i, line in enumerate(lines):
        pen.text((6, image.shape[0] + 3 + i * line_height), line, fill=(225, 228, 232), font=face)
    return np.asarray(canvas)


def resize(image, width):
    """Shrink or enlarge to a given width with a suitable filter."""
    if image.shape[1] == width:
        return image
    height = int(round(image.shape[0] * width / image.shape[1]))
    mode = cv2.INTER_AREA if width < image.shape[1] else cv2.INTER_CUBIC
    return cv2.resize(image, (width, height), interpolation=mode)


def grid(tiles, columns, gap=6, background=(32, 35, 40)):
    """Arrange equally wide tiles in rows."""
    rows = []
    width = max(tile.shape[1] for tile in tiles)
    for k in range(0, len(tiles), columns):
        row = tiles[k:k + columns]
        height = max(tile.shape[0] for tile in row)
        line = np.full((height + gap, columns * (width + gap) + gap, 3), background, dtype=np.uint8)
        for i, tile in enumerate(row):
            x = gap + i * (width + gap)
            line[gap:gap + tile.shape[0], x:x + tile.shape[1]] = tile
        rows.append(line)
    rows.append(np.full((gap, rows[0].shape[1], 3), background, dtype=np.uint8))
    return np.vstack(rows)


def summary_lines(metadata):
    """Two short caption lines for a sample."""
    pipeline = metadata["pipeline"]
    distance = pipeline["distance_m"]
    degraded = metadata["degraded"]
    first = (f"{metadata['sample_id']}  {degraded['water']['profile']} / {degraded['lighting']['profile']}"
             + (f"  {distance:.2f} m" if distance is not None else "  no pipe"))
    kind = metadata["capture"]["hard_kind"] or metadata["capture"]["category"]
    defects = [f"{d['class']} {d['subtype']} ({d['visibility'].replace('_', ' ')})" for d in metadata["defects"]]
    text = "; ".join(defects[:2]) + (f"; +{len(defects) - 2}" if len(defects) > 2 else "")
    return [first, f"{kind}: {text}" if defects else kind]


def sample_tile(degraded, reference, masks, metadata, width=420):
    """Degraded picture, reference picture and overlay side by side with a caption."""
    parts = [resize(part, width) for part in (degraded, reference, draw_masks(reference, masks))]
    gap = np.full((parts[0].shape[0], 4, 3), (16, 18, 22), dtype=np.uint8)
    return caption(np.hstack([parts[0], gap, parts[1], gap, parts[2]]),
                   ["   ".join(summary_lines(metadata))], size=max(11, width // 28))


def defect_crops(degraded, reference, document, metadata, box=150, zoom=3):
    """Enlarged cut-outs around every labelled defect: degraded, reference, reference with polygons."""
    tiles = []
    height, width = reference.shape[:2]
    for defect in metadata["defects"]:
        points = np.array([p for s in document["shapes"] if s["group_id"] == defect["group_id"]
                           and s["label"] == defect["class"] for p in s["points"]])
        if not len(points):
            continue
        middle = 0.5 * (points.min(0) + points.max(0))
        half = int(np.clip(0.6 * (points.max(0) - points.min(0)).max(), box // 2, 1.6 * box))
        x0 = int(np.clip(middle[0] - half, 0, max(width - 2 * half, 0)))
        y0 = int(np.clip(middle[1] - half, 0, max(height - 2 * half, 0)))
        window = (slice(y0, min(y0 + 2 * half, height)), slice(x0, min(x0 + 2 * half, width)))
        factor = box * zoom / (2.0 * half)
        size = (int(round((window[1].stop - x0) * factor)), int(round((window[0].stop - y0) * factor)))
        parts = [cv2.resize(picture[window], size, interpolation=cv2.INTER_CUBIC if factor > 1 else cv2.INTER_AREA)
                 for picture in (degraded, reference)]
        moved = {"shapes": [dict(s, points=[[(x - x0), (y - y0)] for x, y in s["points"]])
                            for s in document["shapes"] if s["label"] != "pipeline"]}
        parts.append(draw_polygons(parts[1].copy(), moved, factor))
        seen, clean = defect["contrast"]["degraded"], defect["contrast"]["reference"]
        line = (f"{metadata['sample_id']} {defect['id']} {defect['subtype']}  {defect['width_mean_mm']:.1f} mm = "
                f"{defect['mean_width_px']:.2f} px  {defect['distance_m']:.2f} m  dE ref {_text(clean['delta_e'])}"
                f" deg {_text(seen['delta_e'])} cnr {_text(seen['cnr'])}  {defect['visibility']}")
        tiles.append(caption(np.hstack(parts), [line], size=14))
    return tiles


def _text(value):
    return "-" if value is None else f"{value:.1f}"


def columns_for(count, wide=2.0):
    """Number of columns that gives a sheet of pleasant proportions."""
    return max(1, int(round(math.sqrt(count / wide))))
