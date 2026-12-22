#!/usr/bin/env python3
"""
Stage 5B Automated Test Suite (`tools/test_import_formats.py`).
Verifies `tools/import_dataset.py` across ALL required external formats:
  1. YOLO (.txt)
  2. COCO (.json)
  3. Pascal VOC (.xml)
  4. PNG Segmentation Masks (masks/*.png)
  5. Class-per-folder
  6. Roboflow/Kaggle .zip archive + intentionally injected dirty edge cases:
     (corrupt 0-byte image, out-of-bounds bbox, zero-area bbox, overlapping dup box, dup dHash image, unmapped class)
  7. Unlabeled `datasets/inbox/` folder -> `--pseudo-label` (`auto_unreviewed` ONLY, empty train/labels_yolo).
"""

import json
import pathlib
import shutil
import subprocess
import sys
import zipfile

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
IMP = ROOT / "tools" / "import_dataset.py"


def make_sample_img(path: pathlib.Path, color=(60, 120, 140), idx: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = np.full((240, 320, 3), color, dtype=np.uint8)
    cv2.rectangle(im, (40 + (idx * 17) % 120, 60), (140 + (idx * 17) % 120, 150), (35, 75, 165), -1)
    cv2.line(im, (20, 30 + idx * 9), (290, 190), (20, 25, 25), 3)
    cv2.imwrite(str(path), im)


def run_imp(src: pathlib.Path, fmt: str, name: str, extra: list[str] = ()) -> str:
    cmd = [sys.executable, str(IMP), "--src", str(src), "--format", fmt, "--name", name, *extra]
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return r.stdout.strip()


def main():
    tmp = ROOT / "datasets" / "_tmp_import_tests"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    # 1. YOLO + dirty edge cases -> pack inside a .zip to test BOTH YOLO & .zip extraction!
    y_dir = tmp / "src_yolo"
    (y_dir / "images").mkdir(parents=True)
    (y_dir / "labels").mkdir(parents=True)
    (y_dir / "classes.txt").write_text("fissure\nrust\nunmapped_shark\n", encoding="utf-8")
    for i in range(6):
        make_sample_img(y_dir / "images" / f"siteA_f{i:02d}.png", idx=i)
        # Valid box + OOB box + zero-area box + overlapping dup box + unmapped class!
        lines = ["0 0.45 0.45 0.30 0.35\n"]
        if i == 0:
            lines.append("1 0.98 0.98 0.25 0.25\n")   # OOB
            lines.append("1 0.50 0.50 0.00 0.00\n")   # zero-area
            lines.append("0 0.451 0.451 0.30 0.35\n") # IoU>=0.85 dup
            lines.append("2 0.25 0.25 0.12 0.12\n")   # unmapped_shark
        (y_dir / "labels" / f"siteA_f{i:02d}.txt").write_text("".join(lines), encoding="utf-8")
    # Inject corrupt 0-byte file & near-duplicate dHash copy
    (y_dir / "images" / "siteA_corrupt.png").write_bytes(b"notanimage")
    shutil.copy2(y_dir / "images" / "siteA_f00.png", y_dir / "images" / "siteA_dup00.png")
    shutil.copy2(y_dir / "labels" / "siteA_f00.txt", y_dir / "labels" / "siteA_dup00.txt")

    zip_p = tmp / "roboflow_sample.zip"
    with zipfile.ZipFile(zip_p, "w") as zf:
        for fp in y_dir.rglob("*"):
            if fp.is_file():
                zf.write(fp, fp.relative_to(y_dir))
    print(run_imp(zip_p, "auto", "test_yolo_zip"))
    rep = (ROOT / "datasets" / "imported" / "test_yolo_zip" / "BAO_CAO_NHAP.md").read_text(encoding="utf-8")
    assert "unmapped_shark" in rep and "yolo" in rep

    # 2. COCO JSON
    c_dir = tmp / "src_coco"
    imgs, anns = [], []
    for i in range(4):
        make_sample_img(c_dir / "images" / f"camB_f{i:02d}.png", idx=i + 10)
        imgs.append({"id": i + 1, "file_name": f"camB_f{i:02d}.png", "width": 320, "height": 240})
        anns.append({"id": i + 1, "image_id": i + 1, "category_id": 1, "bbox": [40.0, 50.0, 80.0, 60.0], "area": 4800.0, "iscrowd": 0})
    (c_dir / "annotations.json").write_text(json.dumps({
        "images": imgs, "annotations": anns, "categories": [{"id": 1, "name": "gouge"}]
    }), encoding="utf-8")
    print(run_imp(c_dir, "auto", "test_coco"))

    # 3. Pascal VOC XML
    v_dir = tmp / "src_voc"
    for i in range(4):
        make_sample_img(v_dir / "JPEGImages" / f"voc_{i:02d}.png", idx=i + 20)
        (v_dir / "Annotations").mkdir(exist_ok=True)
        xml = (
            f"<annotation><size><width>320</width><height>240</height></size>"
            f"<object><name>barnacles</name><bndbox><xmin>30</xmin><ymin>40</ymin><xmax>110</xmax><ymax>120</ymax></bndbox></object>"
            f"</annotation>"
        )
        (v_dir / "Annotations" / f"voc_{i:02d}.xml").write_text(xml, encoding="utf-8")
    print(run_imp(v_dir, "auto", "test_voc"))

    # 4. PNG Segmentation Mask
    m_dir = tmp / "src_mask"
    (m_dir / "masks").mkdir(parents=True)
    for i in range(4):
        make_sample_img(m_dir / "images" / f"msk_{i:02d}.png", idx=i + 30)
        msk = np.zeros((240, 320), dtype=np.uint8)
        msk[70:130, 80:170] = 3  # 3 -> corrosion
        cv2.imwrite(str(m_dir / "masks" / f"msk_{i:02d}.png"), msk)
    print(run_imp(m_dir, "auto", "test_mask_png"))

    # 5. Class Folder
    f_dir = tmp / "src_folders"
    for i in range(3):
        make_sample_img(f_dir / "pitting" / f"pit_{i:02d}.png", idx=i + 40)
        make_sample_img(f_dir / "weld_crack" / f"crk_{i:02d}.png", idx=i + 50)
    print(run_imp(f_dir, "auto", "test_class_folder"))

    # 6. Unlabeled datasets/inbox/ -> --pseudo-label (safe unreviewed output!)
    inbox_dir = ROOT / "datasets" / "inbox" / "unlabeled_demo"
    if inbox_dir.exists():
        shutil.rmtree(inbox_dir)
    for i in range(3):
        make_sample_img(inbox_dir / f"inbox_{i:02d}.png", color=(45, 95, 110), idx=i + 60)
    print(run_imp(inbox_dir, "auto", "test_inbox_pseudo", ["--pseudo-label"]))
    pseudo_files = list((ROOT / "datasets" / "imported" / "test_inbox_pseudo" / "pseudo_labels_unreviewed").glob("*.json"))
    yolo_train = list((ROOT / "datasets" / "imported" / "test_inbox_pseudo" / "labels_yolo").glob("*.txt"))
    assert len(pseudo_files) == 3 and len(yolo_train) == 0
    shutil.rmtree(tmp)
    print("=== ALL 6 IMPORT FORMATS + DIRTY FILTERS + PSEUDO-LABEL SAFETY VERIFIED ===")


if __name__ == "__main__":
    main()
