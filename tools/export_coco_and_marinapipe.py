#!/usr/bin/env python3
"""Export paired S1-S4 Stonefish dataset into COCO Instance/Polygon JSON + MarinaPipe-compatible masks.

Generates directly inside datasets/s1_s4_paired/:
  1. annotations/instances_{train,val,test,test_hard}.json
     Standard MS-COCO format with pixel-exact polygon segmentations, tight bounding boxes, and
     categories [{id:1, name:'pipe'}, {id:2, name:'crack'}, {id:3, name:'corrosion'}] across all
     Jerlov S1-S4 images (ready for Detectron2 / MMDetection / Mask2Former / Ultralytics YOLO-Seg).
  2. marinapipe_compat/{train,val,test,test_hard}/masks/*.png
     Binary pipeline segmentation masks (0=background, 255=pipe+defects) matching the format of
     remaro-network/MarinaPipe-dataset for direct sim-to-real transfer & evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DS = REPO_ROOT / "datasets" / "s1_s4_paired"

CATEGORIES = [
    {"id": 1, "name": "pipe", "supercategory": "infrastructure"},
    {"id": 2, "name": "crack", "supercategory": "defect"},
    {"id": 3, "name": "corrosion", "supercategory": "defect"},
]


def extract_polygons(binary_mask: np.ndarray, min_area: float = 25.0) -> List[Dict]:
    """Extract COCO-compatible polygons, bboxes, and areas from connected contours."""
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    items: List[Dict] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area or len(cnt) < 3:
            continue
        # Simplify gently so polygons stay compact yet pixel-accurate
        eps = 0.0025 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps, True)
        if len(approx) < 3:
            approx = cnt
        seg = approx.reshape(-1).astype(float).tolist()
        if len(seg) < 6:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        items.append({
            "segmentation": [seg],
            "bbox": [float(x), float(y), float(w), float(h)],
            "area": area,
        })
    return items


def export_split(ds_root: Path, split: str) -> Dict:
    """Export one split to COCO JSON and MarinaPipe binary masks."""
    split_dir = ds_root / split
    masks_dir = split_dir / "masks"
    imgs_root = split_dir / "images"
    if not masks_dir.exists() or not imgs_root.exists():
        return {"split": split, "images": 0, "annotations": 0}

    mp_masks_dir = ds_root / "marinapipe_compat" / split / "masks"
    mp_masks_dir.mkdir(parents=True, exist_ok=True)

    stage_dirs = sorted(d for d in imgs_root.iterdir() if d.is_dir())
    images_list: List[Dict] = []
    anns_list: List[Dict] = []
    img_id = 0
    ann_id = 0

    for mask_path in sorted(masks_dir.glob("*.png")):
        stem = mask_path.stem
        mask = np.array(Image.open(mask_path), dtype=np.uint8)
        h, w = mask.shape[:2]

        # MarinaPipe-compatible binary pipeline mask (pipe + defects on pipe = 255, background = 0)
        mp_bin = np.where(mask > 0, 255, 0).astype(np.uint8)
        Image.fromarray(mp_bin, mode="L").save(mp_masks_dir / f"{stem}.png", compress_level=6)

        # Extract polygons once per pose (shared across all S1-S4 Jerlov levels!)
        per_class_polys: Dict[int, List[Dict]] = {}
        for cls_id in (1, 2, 3):
            if cls_id == 1:
                bin_m = (mask > 0).astype(np.uint8)  # full pipe silhouette including surface defects
                min_a = 400.0
            else:
                bin_m = (mask == cls_id).astype(np.uint8)
                min_a = 25.0
            per_class_polys[cls_id] = extract_polygons(bin_m, min_area=min_a)

        for sdir in stage_dirs:
            img_path = sdir / f"{stem}.png"
            if not img_path.exists():
                continue
            img_id += 1
            rel_file = img_path.relative_to(ds_root).as_posix()
            images_list.append({
                "id": img_id,
                "file_name": rel_file,
                "width": w,
                "height": h,
                "stage": sdir.name,
                "pose_id": stem,
            })
            for cls_id, polys in per_class_polys.items():
                for poly in polys:
                    ann_id += 1
                    anns_list.append({
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": cls_id,
                        "segmentation": poly["segmentation"],
                        "area": poly["area"],
                        "bbox": poly["bbox"],
                        "iscrowd": 0,
                    })

    coco = {
        "info": {
            "description": f"MOLA AUV Underwater Pipeline Paired S1-S4 Dataset ({split})",
            "version": "1.6-s1s4",
            "source": "Stonefish 1.6 SegmentationCamera + Disjoint TrainVal/Test 3D Defects",
        },
        "categories": CATEGORIES,
        "images": images_list,
        "annotations": anns_list,
    }
    ann_dir = ds_root / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    out_json = ann_dir / f"instances_{split}.json"
    out_json.write_text(json.dumps(coco), encoding="utf-8")
    return {
        "split": split,
        "images": len(images_list),
        "annotations": len(anns_list),
        "coco_json": str(out_json.relative_to(ds_root).as_posix()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Export S1-S4 dataset to COCO JSON and MarinaPipe binary masks.")
    ap.add_argument("--dataset-dir", type=Path, default=DEFAULT_DS)
    args = ap.parse_args()

    results = []
    for split in ("train", "val", "test", "test_hard"):
        results.append(export_split(args.dataset_dir, split))
    print(json.dumps({"exported": results}, indent=2))


if __name__ == "__main__":
    main()
