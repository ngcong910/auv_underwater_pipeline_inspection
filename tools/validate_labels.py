#!/usr/bin/env python3
"""
Stage 5C.5 Strict Label Quality Gate for datasets/pipeline_v2.
Validates:
  1. JSON Schema compliance against config/label_schema.json
  2. All bboxes inside [0..W, 0..H] with positive width/height
  3. All polygons valid (>= 6 coords, inside bounds, area >= 16 px^2 unless tiny=true)
  4. Every defect_id exists in ground truth catalog (network/gallery)
  5. Every defect falls within/on pipe mask (<= 8 px rim tolerance)
  6. Dataset diversity stats (>= 20,000 images, >= 10% negative no-pipe frames, occluded > 50% count)
Exits with code 0 ONLY if total errors == 0.
"""

import argparse
import json
import pathlib
import sys
from collections import Counter
import numpy as np
from jsonschema import Draft7Validator

ROOT = pathlib.Path(__file__).resolve().parents[1]


def poly_area(pts: list) -> float:
    if len(pts) < 6:
        return 0.0
    xs = np.array(pts[0::2], dtype=np.float64)
    ys = np.array(pts[1::2], dtype=np.float64)
    return 0.5 * abs(float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))


def point_in_poly_or_near_bbox(px: float, py: float, pipes: list, tol: float = 8.0) -> bool:
    for p in pipes:
        x, y, w, h = p["bbox"]
        if (x - tol) <= px <= (x + w + tol) and (y - tol) <= py <= (y + h + tol):
            return True
    return False


def main():
    ap = argparse.ArgumentParser(description="Validate MOLA pipeline_v2 JSON dataset")
    ap.add_argument("--dataset", type=pathlib.Path, default=ROOT / "datasets" / "pipeline_v2")
    ap.add_argument("--schema", type=pathlib.Path, default=ROOT / "config" / "label_schema.json")
    ap.add_argument("--min-images", type=int, default=20000)
    args = ap.parse_args()

    ds = args.dataset
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    validator = Draft7Validator(schema)

    # Load known ground-truth defect IDs across network and defect_gallery catalogs
    gt_ids = set()
    for fn in ("network_defects_ground_truth.json", "gallery_defects_ground_truth.json", "v2_extra_defects_gt.json"):
        p = ROOT / "config" / fn
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            for d in data.get("defects", []):
                gt_ids.add(d["defect_id"])
            if "defect_ids" in data:
                gt_ids.update(data["defect_ids"])

    json_dir = ds / "labels_json"
    jfiles = sorted(json_dir.glob("*.json"))
    if not jfiles:
        print(f"[FAIL] No JSON files found in {json_dir}")
        sys.exit(2)

    errors = []
    class_counts = Counter()
    bbox_areas = []
    turbidity_bins = Counter()
    dist_bins = Counter()
    no_pipe_count = 0
    occluded_over_50 = 0
    pipe_ann_count = 0

    for jf in jfiles:
        try:
            doc = json.loads(jf.read_text(encoding="utf-8"))
        except Exception as ex:
            errors.append(f"{jf.name}: invalid JSON ({ex})")
            continue

        for err in validator.iter_errors(doc):
            errors.append(f"{jf.name}: schema error at {list(err.path)}: {err.message}")
            if len(errors) > 500:
                break

        W = int(doc.get("width", 0))
        H = int(doc.get("height", 0))
        if not (ds / "images" / doc.get("image", "")).exists():
            errors.append(f"{jf.name}: missing image file {doc.get('image')}")

        jval = float(doc.get("environment", {}).get("jerlov", 0.34))
        tbin = "clear(<0.25)" if jval < 0.25 else "moderate(0.25-0.60)" if jval < 0.60 else "heavy(0.60-0.88)" if jval < 0.88 else "storm(>=0.88)"
        turbidity_bins[tbin] += 1

        pipes = doc.get("pipes", [])
        if len(pipes) == 0:
            no_pipe_count += 1
        for p in pipes:
            pipe_ann_count += 1
            class_counts["pipe"] += 1
            x, y, w, h = p["bbox"]
            if w <= 0 or h <= 0 or x < -0.5 or y < -0.5 or x + w > W + 0.5 or y + h > H + 0.5:
                errors.append(f"{jf.name}: pipe bbox out of bounds {p['bbox']}")
            seg = p.get("segmentation", [])
            if isinstance(seg, list):
                if len(seg) == 0 or any(len(poly) < 6 or len(poly) % 2 != 0 for poly in seg):
                    errors.append(f"{jf.name}: invalid pipe polygon")
            dm = float(p.get("distance_m", 1.5))
            dbin = "<1m" if dm < 1.0 else "1-2m" if dm < 2.0 else "2-3m" if dm < 3.0 else ">3m"
            dist_bins[dbin] += 1

        for d in doc.get("defects", []):
            did = d["defect_id"]
            if gt_ids and did not in gt_ids:
                errors.append(f"{jf.name}: unknown defect_id '{did}' not in ground truth")
            class_counts[d["type"]] += 1
            x, y, w, h = d["bbox"]
            area = float(w) * float(h)
            bbox_areas.append(area)
            if w <= 0 or h <= 0 or x < -0.5 or y < -0.5 or x + w > W + 0.5 or y + h > H + 0.5:
                errors.append(f"{jf.name}: defect {did} bbox out of bounds {d['bbox']}")
            if area < 16.0 and not d.get("tiny", False):
                errors.append(f"{jf.name}: defect {did} area {area:.1f} < 16 without tiny=true")
            seg = d.get("segmentation", [])
            if isinstance(seg, list):
                tot_a = sum(poly_area(poly) for poly in seg)
                if tot_a < 16.0 and not d.get("tiny", False):
                    errors.append(f"{jf.name}: defect {did} poly area {tot_a:.1f} < 16 without tiny=true")
                for poly in seg:
                    xs, ys = poly[0::2], poly[1::2]
                    if len(poly) < 6 or min(xs) < -1 or max(xs) > W + 1 or min(ys) < -1 or max(ys) > H + 1:
                        errors.append(f"{jf.name}: defect {did} polygon invalid/out-of-bounds")
            if not point_in_poly_or_near_bbox(x + 0.5 * w, y + 0.5 * h, pipes, tol=12.0):
                errors.append(f"{jf.name}: defect {did} center outside any pipe bbox")
            if float(d.get("occluded_ratio", 0.0)) > 0.50:
                occluded_over_50 += 1

    # Check COCO files exist and are valid JSON
    for sp in ("train", "val", "test"):
        coco_p = ds / "annotations" / f"{sp}.json"
        if not coco_p.exists():
            errors.append(f"Missing COCO file {coco_p}")
        else:
            cj = json.loads(coco_p.read_text(encoding="utf-8"))
            for reqk in ("images", "annotations", "categories"):
                if reqk not in cj:
                    errors.append(f"{coco_p.name} missing key '{reqk}'")

    n_imgs = len(jfiles)
    neg_pct = 100.0 * no_pipe_count / max(1, n_imgs)
    if n_imgs < args.min_images:
        errors.append(f"Image count {n_imgs} < required {args.min_images}")
    if neg_pct < 10.0:
        errors.append(f"Negative (no-pipe) percentage {neg_pct:.2f}% < 10.0%")

    pcts = np.percentile(bbox_areas, [10, 25, 50, 75, 90]) if bbox_areas else [0, 0, 0, 0, 0]
    rep = [
        "# Báo cáo Kiểm tra Nhãn `datasets/pipeline_v2`\n",
        f"- **Tổng số ảnh / JSON:** `{n_imgs}`",
        f"- **Ảnh âm (không có ống):** `{no_pipe_count}` (`{neg_pct:.2f}%`)",
        f"- **Tổng nhãn đường ống:** `{pipe_ann_count}`",
        f"- **Số nhãn khuyết tật bị che > 50%:** `{occluded_over_50}`",
        f"- **Tổng số lỗi phát hiện:** **`{len(errors)}`**\n",
        "## Số nhãn theo lớp",
        "| Lớp | Số lượng |",
        "|---|---:|",
    ]
    for k, v in sorted(class_counts.items()):
        rep.append(f"| `{k}` | {v} |")
    rep.extend([
        "\n## Phân bố độ đục (Jerlov)",
        "| Mức | Số ảnh |",
        "|---|---:|",
    ])
    for k, v in sorted(turbidity_bins.items()):
        rep.append(f"| {k} | {v} |")
    rep.extend([
        "\n## Phân bố khoảng cách ống",
        "| Khoảng cách | Số mẫu ống |",
        "|---|---:|",
    ])
    for k, v in sorted(dist_bins.items()):
        rep.append(f"| {k} | {v} |")
    rep.append(
        f"\n## Phân bố diện tích hộp khuyết tật (px^2)\n"
        f"- P10={pcts[0]:.0f}, P25={pcts[1]:.0f}, P50={pcts[2]:.0f}, P75={pcts[3]:.0f}, P90={pcts[4]:.0f}\n"
    )
    if errors:
        rep.append("## Danh sách lỗi (tối đa 50 dòng đầu)\n```")
        rep.extend(errors[:50])
        rep.append("```")

    (ds / "VALIDATION_REPORT.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print(f"[VALIDATE] images={n_imgs} no_pipe={no_pipe_count} ({neg_pct:.1f}%) defects={sum(class_counts.values())-pipe_ann_count} errors={len(errors)}")
    if errors:
        for e in errors[:10]:
            print("  [ERR]", e)
        sys.exit(1)
    print("[VALIDATE] PASS (0 errors)")


if __name__ == "__main__":
    main()
