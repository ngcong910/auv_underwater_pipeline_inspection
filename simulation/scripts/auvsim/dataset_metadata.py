"""Masks, LabelMe file and metadata of one captured sample.

The label pass says which pixels show a defect, the generated geometry says how large the defect
would be without anything in front of it, and the two pictures say how well it can be seen.  A
defect is never removed because it is hard to see: its visibility is measured and written down.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from . import dataset_labels as labels
from .dataset_capture import body_to_quaternion
from .dataset_common import (CLASSES, POSE_COLUMNS, VELOCITY_COLUMNS, Camera, DatasetError,
                             decode_depth, decode_ids, read_json, read_png, rounded, srgb_to_lab,
                             write_json, write_png)
from .dataset_scene import projected_faces

SCHEMA_VERSION = "1.0"
VISIBILITY_CLASSES = ("clear", "degraded", "barely_visible", "not_visible")
MAX_DEFECT_RANGE_M = 30.0

MASK_RULE = ("a pixel belongs to a class when at least 1 of the {n} samples of the {k}x{k} finer label "
             "pass shows it (coverage >= 1/{n}); crack and corrosion pixels are also pipeline")
THIN_CRACK_RULE = ("samples can miss a crack narrower than 1/3 px: pixels crossed by its visible centreline "
                   "are added where the projected opening is at least 1/9 px")
POLYGON_RULE = ("outlines run 1/8 px inside the edge of their pixels, so no polygon is degenerate and the "
                "LabelMe raster gives the mask back; one polygon per 8-connected island, islands of one "
                "defect share group_id, holes are joined to the outline by a zero-width cut")


@dataclass(frozen=True)
class VisibilityRule:
    """Limits for the coarse visibility classes, applied to the degraded picture.

    delta_e = CIE76 colour difference between the defect and the coating around it, cnr = the same
    difference divided by the colour noise of that coating (after removing slow shading).  A defect
    gets the worst class any of its numbers asks for.  The limits were set by comparing the numbers
    with enlarged cut-outs of about 100 rendered defects; they describe the visibility for a human
    observer roughly and are no claim about a detector.
    """

    not_visible: tuple = (2.0, 0.5, 5)         # delta_e, cnr, mask pixels below these
    barely_visible: tuple = (5.0, 1.0, 20)
    degraded: tuple = (12.0, 2.0, 60)

    def classify(self, delta_e, cnr, pixels):
        """Class of a defect with the given measurements."""
        if delta_e is None or cnr is None:
            return "not_visible"
        for name in ("not_visible", "barely_visible", "degraded"):
            limit = getattr(self, name)
            if delta_e < limit[0] or cnr < limit[1] or pixels < limit[2]:
                return name
        return "clear"

    def text(self):
        """Rule in words, stored in every metadata file."""
        parts = [f"{name}: delta_e < {a} or cnr < {b} or fewer than {c} px"
                 for name in ("not_visible", "barely_visible", "degraded")
                 for a, b, c in [getattr(self, name)]]
        return ("measured in the degraded picture against the coating around the defect; "
                + "; ".join(parts) + "; clear otherwise; the first rule that fits decides")


RULE = VisibilityRule()


# ------------------------------------------------------------------------------------ measurements
def _disc(radius):
    size = 2 * int(radius) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def contrast(lab, defect, surround):
    """Colour difference between a defect and its surroundings, and its ratio to their noise.

    The colour of the surroundings is fitted with a smooth function of the position (constant,
    plane or paraboloid, depending on the number of pixels), so the light falling off along the
    pipe does not count as noise.
    """
    rows, columns = np.nonzero(defect)
    ring_rows, ring_columns = np.nonzero(surround)
    if not len(rows) or len(ring_rows) < 12:
        return {"delta_e": None, "cnr": None}
    middle = np.array([ring_rows.mean(), ring_columns.mean()])
    size = max(float(np.ptp(ring_rows)), float(np.ptp(ring_columns)), 1.0)
    terms = 6 if len(ring_rows) >= 200 else (3 if len(ring_rows) >= 30 else 1)

    def basis(r, c):
        y, x = (r - middle[0]) / size, (c - middle[1]) / size
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)[:, :terms]

    outside = lab[surround].astype(np.float64)
    fit, *_ = np.linalg.lstsq(basis(ring_rows, ring_columns), outside, rcond=None)
    rest = outside - basis(ring_rows, ring_columns) @ fit
    difference = (lab[defect].astype(np.float64) - basis(rows, columns) @ fit).mean(0)
    noise = math.sqrt(float((rest ** 2).sum()) / max(len(rest) - terms, 1))
    size = float(np.linalg.norm(difference))
    return {"delta_e": round(size, 2), "cnr": round(size / max(noise, 0.25), 2)}


def surround_of(defect, any_defect, pipeline, width_px):
    """Undamaged coating in a ring around a defect; the ring starts 2 px away from every defect."""
    reach = int(np.clip(round(width_px), 5, 24)) + 2
    rows, columns = np.flatnonzero(defect.any(1)), np.flatnonzero(defect.any(0))
    out = np.zeros_like(defect)
    if not len(rows):
        return out
    window = (slice(max(rows[0] - reach, 0), rows[-1] + reach + 1),
              slice(max(columns[0] - reach, 0), columns[-1] + reach + 1))
    near = cv2.dilate(defect[window].astype(np.uint8), _disc(reach)).astype(bool)
    blocked = cv2.dilate(any_defect[window].astype(np.uint8), _disc(2)).astype(bool)
    out[window] = near & ~blocked & pipeline[window]
    return out


def path_projection(scene, defect, camera, centre, rotation, spacing=0.25):
    """Points along the lines of a crack, at most `spacing` pixels apart.

    Returns image coordinates, depth along the view axis, projected opening in pixels and the
    step length in pixels for the parts that face the camera inside the picture, or None.
    """
    columns = []
    for path, widths in crack_lines(defect):
        points, normals = scene.surface(path[:, 0], path[:, 1], 0.0007)
        u, v, z = camera.project(points, centre, rotation)
        ok = (z > camera.near).all()
        if not ok or len(points) < 2:
            continue
        facing = ((centre - points) * normals).sum(1) > 0.0
        step = np.hypot(np.diff(u), np.diff(v))
        length = np.linalg.norm(np.diff(points, axis=0), axis=1)
        across = np.cross(normals[:-1] + normals[1:], np.diff(points, axis=0))
        across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-12)
        middle = 0.5 * (points[:-1] + points[1:])
        mu, mv, _ = camera.project(middle, centre, rotation)
        nu, nv, _ = camera.project(middle + 1e-3 * across, centre, rotation)
        du, dv = np.diff(u) / np.maximum(step, 1e-9), np.diff(v) / np.maximum(step, 1e-9)
        scale = np.abs((nu - mu) * dv - (nv - mv) * du)             # px per mm across the line
        opening = scale * 0.5 * (widths[:-1] + widths[1:])
        for k in np.flatnonzero((facing[:-1] & facing[1:]) & (length > 0)):
            count = max(1, int(math.ceil(step[k] / spacing)))
            t = (np.arange(count) + 0.5) / count
            columns.append(np.stack([u[k] + t * (u[k + 1] - u[k]), v[k] + t * (v[k + 1] - v[k]),
                                     z[k] + t * (z[k + 1] - z[k]), np.full(count, opening[k]),
                                     np.full(count, step[k] / count)], 1))
    if not columns:
        return None
    table = np.concatenate(columns)
    inside = camera.inside(table[:, 0], table[:, 1], table[:, 2])
    return table[inside] if inside.any() else None


def crack_lines(defect):
    """Centre lines of a crack: list of (points (s [m], theta [rad]), opening [mm])."""
    out = []
    shape = defect.entry.get("shape") or {}
    for item in shape.get("lines", shape.get("polylines", shape.get("paths", []))):
        if not isinstance(item, dict):
            continue
        points = np.asarray(item["points"] if "points" in item else
                            np.column_stack([item["s_m"], item["theta_deg"]]), dtype=float).copy()
        points[:, 1] = np.radians(points[:, 1])
        widths = item.get("widths_mm", item.get("width_mm", defect.width_mean_mm))
        widths = np.broadcast_to(np.asarray(widths, dtype=float), (len(points),))
        out.append((points, widths))
    return out


def add_thin_lines(region_mask, line, ids, surface_ids, factor):
    """Add centreline pixels of a thin crack to its mask; returns the number of new pixels.

    A point counts only when the label pass shows the pipe surface there, so a part hidden by sand
    or by the pipe itself stays unlabelled.
    """
    use = line[line[:, 3] >= 1.0 / 9.0]
    if not len(use):
        return 0
    height, width = ids.shape
    column = np.clip((use[:, 0] * factor).astype(int), 0, width - 1)
    row = np.clip((use[:, 1] * factor).astype(int), 0, height - 1)
    seen = surface_ids[ids[row, column]]
    column, row = column[seen] // factor, row[seen] // factor
    before = np.count_nonzero(region_mask)
    region_mask[row, column] = True
    return int(np.count_nonzero(region_mask) - before)


def pipe_view(scene, masks, depth, camera, centre, rotation, seed=0, count=3000):
    """Distance, incidence angle and position on the pipe for a random set of pipeline pixels."""
    rows, columns = np.nonzero(masks["pipeline"] & (depth > 0.0))
    if not len(rows):
        return None
    pick = np.random.default_rng(seed).choice(len(rows), min(count, len(rows)), replace=False)
    u, v = columns[pick] + 0.5, rows[pick] + 0.5
    points = camera.unproject(u, v, depth[rows[pick], columns[pick]], centre, rotation)
    s, theta, radial = scene.locate(points)
    _, _, up, right = scene.frame(s)
    normal = np.cos(theta)[:, None] * up + np.sin(theta)[:, None] * right
    ray = centre - points
    distance = np.linalg.norm(ray, axis=1)
    cosine = np.clip((ray * normal).sum(1) / distance, -1.0, 1.0)
    return {"distance": distance, "incidence": np.degrees(np.arccos(cosine)), "s": s,
            "theta": np.degrees(theta), "radius_error": radial - scene.radius}


def _defect_view(scene, defect, region, depth, camera, centre, rotation):
    """Median distance and incidence angle of the visible part of a defect."""
    rows, columns = np.nonzero(region.mask & (depth > 0.0))
    if len(rows):
        if len(rows) > 500:
            pick = np.linspace(0, len(rows) - 1, 500).astype(int)
            rows, columns = rows[pick], columns[pick]
        points = camera.unproject(columns + 0.5, rows + 0.5, depth[rows, columns], centre, rotation)
        s, theta, _ = scene.locate(points)
    else:
        points, _ = scene.surface(defect.s, defect.theta)
        s, theta = np.array([defect.s]), np.array([defect.theta])
    _, _, up, right = scene.frame(s)
    normal = np.cos(theta)[:, None] * up + np.sin(theta)[:, None] * right
    ray = centre - points
    distance = np.linalg.norm(ray, axis=1)
    cosine = np.clip((ray * normal).sum(1) / distance, -1.0, 1.0)
    return float(np.median(distance)), float(np.median(np.degrees(np.arccos(cosine))))


def _longest_side(mask):
    points = cv2.findNonZero(mask.astype(np.uint8))
    (_, (a, b), _) = cv2.minAreaRect(points)
    return max(a, b) + 1.0


# ------------------------------------------------------------------------------------ sample
def native_effects(condition):
    """Optical effects of the simulator that are active in a condition."""
    water, light = condition["water"], condition["lighting"]
    out = ["absorption", "scattering", "lamp_backscatter"]
    if water["particle_count"] > 0:
        out.append("suspended_particles")
    if light["sun_elevation_deg"] <= 0.0:
        out.append("no_daylight")
    elif light["sun_elevation_deg"] < 20.0:
        out.append("low_daylight")
    lumens = [lamp["lumens"] for lamp in light["lamps"]]
    if max(lumens) > 1.5 * min(lumens):
        out.append("uneven_lamps")
    if min(lamp["cone_deg"] for lamp in light["lamps"]) < 55.0:
        out.append("narrow_lamps")
    if light["exposure_mode"] == "capped":
        out.append("limited_camera_gain")
    return out


def _view_block(view):
    condition = view["condition"]
    log = view["log"]
    out = {"condition": condition["name"], "water": condition["water"], "lighting": condition["lighting"],
           "exposure": _number(log, "exposure", "exposure_used"),
           "converged": _flag(log, "converged"), "frames": _number(log, "frames", "frames_waited"),
           "mean_luminance": view["mean_luminance"], "native_effects": native_effects(condition)}
    return out


def _number(row, *names):
    for name in names:
        if row.get(name, "") != "":
            return float(row[name])
    return None


def _flag(row, name):
    return None if row.get(name, "") == "" else bool(int(float(row[name])))


def build_sample(layout, sample, scene, rule=RULE, agreement=0.99):
    """Everything derived from one capture record: (metadata, LabelMe document, masks)."""
    record = read_json(layout.record(sample))
    if record["scene"] != scene.name:
        raise DatasetError(f"sample {sample} belongs to {record['scene']}, not to {scene.name}")
    camera = Camera.from_dict(record["camera"])
    objects = {int(k): v for k, v in read_json(layout.raw / record["objects"]).items()}
    ids = decode_ids(read_png(layout.label_ids(sample), "RGB"))
    factor = int(record["render"]["label_scale"])
    if ids.shape != (camera.height * factor, camera.width * factor):
        raise DatasetError(f"sample {sample}: the label pass is {ids.shape[1]} x {ids.shape[0]}, expected "
                           f"{camera.width * factor} x {camera.height * factor}")
    unknown = sorted(set(np.unique(ids).tolist()) - set(objects) - {0})
    if labels.PARTICLE_ID in unknown:
        raise DatasetError(f"sample {sample}: the label pass contains suspended particles")
    if unknown:
        raise DatasetError(f"sample {sample}: object ids {unknown[:5]} are missing in the object list")
    depth = decode_depth(read_png(layout.depth(sample), "RGB"))
    if depth.shape != (camera.height, camera.width):
        raise DatasetError(f"sample {sample}: the depth image has the wrong size")
    pose = record["plan"]["pose"]
    centre, rotation = camera.world_pose([pose[k] for k in "xyz"],
                                         [pose[k] for k in ("roll", "pitch", "yaw")])

    masks = labels.class_masks(ids, objects, factor)
    regions = {region.name: region for region in labels.defect_regions(ids, objects, factor)}
    surface_ids = labels.class_table(objects) > 0
    lines, added = {}, {}
    for name, defect in scene.defects.items():
        if defect.label != "crack" or not _in_range(scene, defect, centre):
            continue
        line = path_projection(scene, defect, camera, centre, rotation)
        if line is None:
            continue
        lines[name] = line
        region = regions.get(name) or labels.DefectRegion(name, "crack", np.zeros_like(masks["crack"]), 0, False)
        added[name] = add_thin_lines(region.mask, line, ids, surface_ids, factor)
        if region.pixels:
            regions[name] = region
            masks["crack"] |= region.mask
            masks["pipeline"] |= region.mask
    order = sorted(regions)

    image_path = f"../degraded/{sample}.png"
    document, scores = labels.annotate(masks, [regions[name] for name in order], image_path, agreement)
    groups = {item["description"]: item["group_id"] for item in document["shapes"]}
    pictures = {kind: srgb_to_lab(read_png(getattr(layout, kind)(sample), "RGB"))
                for kind in ("reference", "degraded")}
    any_defect = masks["crack"] | masks["corrosion"]
    defects, offsets = [], []
    for name in order:
        entry, offset = _describe_defect(scene, scene.defects[name], regions[name], lines.get(name),
                                         added.get(name, 0), groups[name], depth, camera, centre,
                                         rotation, masks["pipeline"], any_defect, pictures, factor, rule)
        defects.append(entry)
        if offset is not None:
            offsets.append(offset)
    hidden = []
    for name, defect in scene.defects.items():
        if name not in regions and _in_range(scene, defect, centre):
            if projected_faces(scene.defect_faces(name), camera, centre, rotation)["inside"] >= 1.0:
                hidden.append(name)
    view = pipe_view(scene, masks, depth, camera, centre, rotation)
    metadata = _metadata(record, scene, camera, centre, rotation, pose, masks, ids, objects, factor, view,
                         defects, sorted(hidden), scores, offsets, rule)
    return metadata, document, masks


def _in_range(scene, defect, centre):
    middle = scene.surface(defect.s, defect.theta)[0][0]
    return np.linalg.norm(middle - centre) < MAX_DEFECT_RANGE_M


def centre_offset(mask, centre, expected, fraction):
    """Distance in pixels between a label and the projected defect, from their centres.

    The ends of a long crack are the thinnest part and are the first to be missed.  When the share
    1 - `fraction` of the area is missing at one end, the centre slides along the crack by up to
    that share of half its length although every labelled pixel is on the crack.  This part is
    taken off the component along the main axis; the component across it counts in full.
    """
    rows, columns = np.nonzero(mask)
    points = np.stack([columns - columns.mean(), rows - rows.mean()], 1)
    axis = np.linalg.eigh(points.T @ points)[1][:, 1]
    shift = np.subtract(centre, expected)
    reach = 0.5 * float(np.ptp(points @ axis))
    along = max(0.0, abs(float(shift @ axis)) - (1.0 - fraction) * reach)
    return math.hypot(along, float(shift @ np.array([-axis[1], axis[0]])))


def _describe_defect(scene, defect, region, line, added, group, depth, camera, centre, rotation, pipeline,
                     any_defect, pictures, factor, rule):
    size = projected_faces(scene.defect_faces(defect.name), camera, centre, rotation)
    visible_area = region.samples / factor ** 2
    if line is not None and line[:, 4].sum() > 0.0:
        width = float((line[:, 3] * line[:, 4]).sum() / line[:, 4].sum())
    else:
        width = visible_area / _longest_side(region.mask)
    distance, incidence = _defect_view(scene, defect, region, depth, camera, centre, rotation)
    ring = surround_of(region.mask, any_defect, pipeline, max(width, 1.0))
    seen = {kind: contrast(pictures[kind], region.mask, ring) for kind in ("reference", "degraded")}
    fraction = min(1.0, visible_area / size["area"]) if size["area"] > 0.0 else 0.0
    offset = None
    # the thin ends of a narrow crack are hit by few samples, so its centre says nothing
    if size["centroid"] and not region.truncated and region.samples >= 200 and fraction > 0.95 \
            and width >= 1.0:
        offset = centre_offset(region.mask, region.centre, size["centroid"], fraction)
    entry = {
        "id": defect.name, "class": defect.label, "subtype": defect.subtype, "asset_id": defect.asset_id,
        "seed": defect.seed, "texture": defect.entry.get("texture"), "section": defect.section,
        "group_id": group,
        "s_m": defect.s, "theta_deg": math.degrees(defect.theta), "length_mm": defect.length_mm,
        "width_mean_mm": defect.width_mean_mm, "width_max_mm": defect.width_max_mm,
        "area_mm2": defect.area_mm2, "distance_m": distance, "incidence_deg": incidence,
        "visible_pixels": region.pixels, "visible_area_px": visible_area,
        "projected_area_px": size["area"], "visible_fraction": fraction,
        "in_frame_fraction": size["inside"] / size["area"] if size["area"] > 0.0 else 0.0,
        "facing_fraction": size["facing"], "truncated": bool(region.truncated),
        "mean_width_px": width, "thin_line_pixels": added, "contrast": seen,
        "visibility": rule.classify(seen["degraded"]["delta_e"], seen["degraded"]["cnr"],
                                    region.pixels)}
    return rounded(entry, 4), offset


def _metadata(record, scene, camera, centre, rotation, pose, masks, ids, objects, factor, view, defects,
              hidden, scores, offsets, rule):
    plan, render = record["plan"], record["render"]
    present, counts = np.unique(ids, return_counts=True)
    sections, distractors = {}, []
    kinds = {item["id"]: item["kind"] for item in scene.distractors}
    for number, count in zip(present.tolist(), counts.tolist()):
        name = objects.get(number, "")
        if not labels.classes_of(name):
            continue
        section = scene.section_of(name)
        sections[section] = sections.get(section, 0) + count
        if name in kinds:
            distractors.append({"id": name, "kind": kinds[name], "pixels": round(count / factor ** 2, 1)})
    velocity = plan.get("velocity")
    nearest = scene.locate(centre[None])
    pixels = int(np.count_nonzero(masks["pipeline"]))
    condition = record["views"]["degraded"]["condition"]
    poses = [np.asarray(record["views"][kind]["camera_position_ned_m"]) for kind in ("degraded", "reference")]
    turns = [np.asarray(record["views"][kind]["camera_rotation"]) for kind in ("degraded", "reference")]
    names = {section["index"]: section for section in scene.sections}
    metadata = {
        "schema_version": SCHEMA_VERSION, "sample_id": record["sample_id"],
        "pair_id": f"{record['scene']}-{record['run_id'].split('_')[-1]}-{record['sample_id']}",
        "run_id": record["run_id"],
        "scene": {"id": record["scene"], "seed": record["scene_seed"],
                  "generator_version": record["generator_version"]},
        "capture": {"mode": record["plan_kind"], "simulation_time_s": plan.get("stamp"),
                    "category": plan["category"], "hard_kind": plan.get("hard_kind"),
                    "target": plan.get("target"), "pass": plan.get("pass"),
                    "direction": plan.get("direction"), "block": plan.get("block")},
        "images": {"degraded": f"degraded/{record['sample_id']}.png",
                   "reference": f"reference/{record['sample_id']}.png",
                   "width": camera.width, "height": camera.height, "encoding": "8-bit sRGB PNG"},
        "camera": {"model": "pinhole", "width": camera.width, "height": camera.height,
                   "hfov_deg": camera.hfov_deg, "fx": camera.focal, "fy": camera.focal,
                   "cx": 0.5 * camera.width, "cy": 0.5 * camera.height, "distortion": None,
                   "position_ned_m": centre, "rotation_camera_to_world": rotation.reshape(-1),
                   "mount_position_m": list(camera.position), "mount_rpy_rad": list(camera.rpy)},
        "vehicle": {"position_ned_m": [pose[k] for k in "xyz"],
                    "rpy_rad": [pose[k] for k in POSE_COLUMNS[3:]],
                    "quaternion_wxyz": body_to_quaternion([pose[k] for k in POSE_COLUMNS[3:]]),
                    "velocity_body": {k: velocity[k] if velocity else 0.0 for k in VELOCITY_COLUMNS},
                    "velocity_source": "pose_log" if velocity else "static_survey"},
        "degraded": _view_block(record["views"]["degraded"]),
        "reference": _view_block(record["views"]["reference"]),
        "current": {"profile": record.get("current", {}).get("profile", "calm"),
                    "velocity_ned_m_s": record.get("current", {}).get("velocity_ned_m_s", [0.0, 0.0, 0.0]),
                    "note": "the paired capture freezes the scene; a current has no effect on the pictures"},
        "pipeline": {
            "visible": pixels > 0, "pixels": pixels, "fraction": pixels / masks["pipeline"].size,
            "sections": [{"index": k, "name": names[k]["name"], "kind": names[k]["kind"],
                          "pixels": int(round(v / factor ** 2))} for k, v in sorted(sections.items())],
            "nearest_s_m": float(nearest[0][0]),
            "distance_m": float(np.median(view["distance"])) if view else None,
            "distance_min_m": float(view["distance"].min()) if view else None,
            "incidence_deg": float(np.median(view["incidence"])) if view else None,
            "theta_range_deg": [float(q) for q in np.percentile(view["theta"], (2, 98))] if view else None},
        "defects": defects, "hidden_defects": hidden,
        "distractors": sorted(distractors, key=lambda item: item["id"]),
        "labels": {"label_scale": factor, "mask_rule": MASK_RULE.format(k=factor, n=factor ** 2),
                   "thin_crack_rule": THIN_CRACK_RULE, "polygon_rule": POLYGON_RULE,
                   "polygon_mask_iou": scores, "visibility_rule": rule.text()},
        "degradation": {"native": native_effects(condition), "synthetic": []},
        "rendering": {"engine": "Stonefish 1.6", **render},
        "seeds": {"pipeline": record["scene_seed"], "survey": record["plan_seed"]},
        "checks": {
            "camera_position_error_m": max(record["views"][k]["pose_error_m"] for k in record["views"]),
            "camera_rotation_error_deg": max(record["views"][k]["pose_error_deg"] for k in record["views"]),
            "pair_position_difference_m": float(np.linalg.norm(poses[0] - poses[1])),
            "pair_rotation_difference": float(np.abs(turns[0] - turns[1]).max()),
            "pipe_radius_error_mm": float(np.median(np.abs(view["radius_error"])) * 1e3) if view else None,
            "label_offset_px": float(max(offsets)) if offsets else None}}
    metadata = rounded(metadata, 7)
    for key in ("fraction", "distance_m", "distance_min_m", "incidence_deg", "nearest_s_m", "theta_range_deg"):
        metadata["pipeline"][key] = rounded(metadata["pipeline"][key], 4)
    metadata["labels"]["polygon_mask_iou"] = rounded(scores, 4)
    return metadata


def export_sample(layout, sample, scene, rule=RULE, agreement=0.99):
    """Write masks, annotation and metadata of a sample; returns the metadata."""
    metadata, document, masks = build_sample(layout, sample, scene, rule, agreement)
    for name in CLASSES:
        write_png(layout.mask(sample, name), masks[name].astype(np.uint8) * 255, level=9)
    write_json(layout.annotation(sample), document)
    write_json(layout.metadata(sample), metadata)
    return metadata


# ------------------------------------------------------------------------------------ many samples
_SCENE = None


def _open_scene(folder, data_root):
    global _SCENE
    from .dataset_scene import Scene
    _SCENE = Scene(folder, data_root)


def _export_one(task):
    layout, sample, rule, agreement = task
    try:
        export_sample(layout, sample, _SCENE, rule, agreement)
        return sample, None
    except DatasetError as error:
        return sample, str(error)


def export_samples(layout, samples, scene_folder, data_root, workers=4, rule=RULE, agreement=0.99):
    """Export many samples in parallel; returns {sample: error message} of the failures."""
    from concurrent.futures import ProcessPoolExecutor
    tasks = [(layout, sample, rule, agreement) for sample in samples]
    if workers <= 1 or len(tasks) < 3:
        _open_scene(scene_folder, data_root)
        results = [_export_one(task) for task in tasks]
    else:
        with ProcessPoolExecutor(workers, initializer=_open_scene,
                                 initargs=(scene_folder, data_root)) as pool:
            results = list(pool.map(_export_one, tasks, chunksize=2))
    return {sample: error for sample, error in results if error}
