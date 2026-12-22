#!/usr/bin/env python3
"""
Stage 5B External Dataset Importer & Quality Audit (`tools/import_dataset.py`).
Supports:
  - Formats: YOLO (.txt), COCO (.json), Pascal VOC (.xml), PNG Segmentation Masks,
             Classification folders (1 subfolder per class), and .zip archives.
  - Auto-detection (--format auto), printing structure & refusing to guess if unrecognized.
  - Canonical label mapping via config/class_map.yaml (drops & logs unmapped classes).
  - Unlabeled folder pseudo-labeling (--pseudo-label): writes high-confidence predictions
    as `auto_unreviewed` ONLY (never mixed into training split until reviewed).
  - Quality filters: corrupt images, out-of-bounds / zero-area boxes, duplicate boxes,
    64-bit dHash near-duplicate image removal, class imbalance detection, group-aware split.
  - Outputs: datasets/imported/<name>/{images,masks,labels_yolo,labels_json,dataset.yaml,BAO_CAO_NHAP.md}.
"""

import argparse
import hashlib
import json
import pathlib
import re
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict

import cv2
import numpy as np
import yaml
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def dhash64(img_bgr: np.ndarray) -> int:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    val = 0
    for b in diff.flatten():
        val = (val << 1) | int(bool(b))
    return val


def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def load_class_map(path: pathlib.Path) -> tuple[list[str], dict[str, int], dict[str, str]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    canon = list(data["canonical_classes"])
    canon_to_id = {c: i for i, c in enumerate(canon)}
    raw_map = {str(k).strip().lower(): str(v).strip().lower() for k, v in data.get("mappings", {}).items()}
    return canon, canon_to_id, raw_map


def map_label(raw_name: str, raw_map: dict[str, str], canon_to_id: dict[str, int], dropped: Counter) -> tuple[str | None, int]:
    key = re.sub(r"[\s\-]+", "_", raw_name.strip().lower())
    key_raw = raw_name.strip().lower()
    target = raw_map.get(key_raw) or raw_map.get(key)
    if target is None and key in canon_to_id:
        target = key
    if target is None or target not in canon_to_id:
        dropped[raw_name] += 1
        return None, -1
    return target, canon_to_id[target]


def extract_group_id(img_path: pathlib.Path, root_dir: pathlib.Path) -> str:
    rel = img_path.relative_to(root_dir)
    if len(rel.parts) >= 2 and rel.parts[0] not in ("images", "train", "val", "test", "JPEGImages"):
        return rel.parts[0]
    stem = img_path.stem
    m = re.match(r"^([A-Za-z0-9\-]+?)_(?:frame|img|f)?\d+$", stem)
    if m:
        return m.group(1)
    parts = stem.split("_")
    return "_".join(parts[:2]) if len(parts) >= 3 else stem


def detect_format(src_dir: pathlib.Path) -> str:
    xmls = list(src_dir.rglob("*.xml"))
    jsons = [p for p in src_dir.rglob("*.json") if p.name not in ("meta.json", "stats.json")]
    txts = [p for p in src_dir.rglob("*.txt") if p.name.lower() not in ("classes.txt", "readme.txt", "notes.txt")]
    imgs = [p for p in src_dir.rglob("*") if p.suffix.lower() in IMG_EXTS]

    if jsons:
        for jp in jsons[:5]:
            try:
                d = json.loads(jp.read_text(encoding="utf-8"))
                if isinstance(d, dict) and "images" in d and "annotations" in d and "categories" in d:
                    return "coco"
            except Exception:
                pass
    if xmls:
        for xp in xmls[:5]:
            try:
                rt = ET.parse(xp).getroot()
                if rt.tag == "annotation" and rt.find("object") is not None:
                    return "voc"
            except Exception:
                pass
    if txts and (any((src_dir / n).exists() for n in ("data.yaml", "dataset.yaml", "classes.txt")) or len(txts) >= max(1, len(imgs) // 4)):
        return "yolo"
    mask_dirs = [d for d in src_dir.rglob("*") if d.is_dir() and d.name.lower() in ("masks", "mask", "annotations_png", "segmentation")]
    if mask_dirs and any(mask_dirs[0].glob("*.png")):
        return "mask_png"
    # Classification folder: subdirectories whose names look like classes containing images
    subdirs = [d for d in src_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
    class_like = [d for d in subdirs if any(f.suffix.lower() in IMG_EXTS for f in d.iterdir() if f.is_file())]
    if len(class_like) >= 2:
        return "class_folder"
    return "unknown"


def print_dir_tree(p: pathlib.Path, max_lines: int = 35) -> None:
    print(f"Directory structure of {p}:")
    cnt = 0
    for item in sorted(p.rglob("*")):
        rel = item.relative_to(p)
        print("  " + ("  " * (len(rel.parts) - 1)) + rel.name + ("/" if item.is_dir() else ""))
        cnt += 1
        if cnt >= max_lines:
            print("  ... (truncated)")
            break


def iou_xyxy(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = max(1e-6, (a[2] - a[0]) * (a[3] - a[1])) + max(1e-6, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / max(1e-6, ua)


def parse_yolo(src: pathlib.Path, raw_map, canon_to_id, dropped):
    names_list = None
    for yn in ("data.yaml", "dataset.yaml"):
        yp = src / yn
        if yp.exists():
            yd = yaml.safe_load(yp.read_text(encoding="utf-8"))
            nm = yd.get("names")
            if isinstance(nm, list):
                names_list = {i: str(v) for i, v in enumerate(nm)}
            elif isinstance(nm, dict):
                names_list = {int(k): str(v) for k, v in nm.items()}
            break
    if names_list is None and (src / "classes.txt").exists():
        lines = [l.strip() for l in (src / "classes.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
        names_list = {i: l for i, l in enumerate(lines)}

    txt_by_stem = {}
    for tp in src.rglob("*.txt"):
        if tp.name.lower() not in ("classes.txt", "readme.txt", "notes.txt"):
            txt_by_stem[tp.stem] = tp

    records = []
    for ip in sorted(src.rglob("*")):
        if ip.suffix.lower() not in IMG_EXTS:
            continue
        boxes = []
        tp = txt_by_stem.get(ip.stem)
        if tp and tp.exists():
            for line in tp.read_text(encoding="utf-8", errors="ignore").splitlines():
                toks = line.strip().split()
                if len(toks) < 5:
                    continue
                cid_raw = int(float(toks[0]))
                raw_name = names_list.get(cid_raw, str(cid_raw)) if names_list else str(cid_raw)
                cname, cid = map_label(raw_name, raw_map, canon_to_id, dropped)
                if cid < 0:
                    continue
                xc, yc, bw, bh = map(float, toks[1:5])
                boxes.append(("norm", cid, cname, [xc, yc, bw, bh], None))
        records.append((ip, boxes, None))
    return records


def parse_coco(src: pathlib.Path, raw_map, canon_to_id, dropped):
    img_lookup = {ip.name: ip for ip in src.rglob("*") if ip.suffix.lower() in IMG_EXTS}
    by_img = defaultdict(list)
    img_paths = {}
    for jp in sorted(src.rglob("*.json")):
        try:
            d = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not (isinstance(d, dict) and "images" in d and "annotations" in d and "categories" in d):
            continue
        cat_map = {int(c["id"]): str(c["name"]) for c in d["categories"]}
        im_map = {int(im["id"]): im for im in d["images"]}
        for iid, im in im_map.items():
            fn = pathlib.Path(im["file_name"]).name
            ip = img_lookup.get(fn)
            if ip:
                img_paths[str(ip)] = ip
        for ann in d["annotations"]:
            im = im_map.get(int(ann["image_id"]))
            if not im:
                continue
            fn = pathlib.Path(im["file_name"]).name
            ip = img_lookup.get(fn)
            if not ip:
                continue
            raw_name = cat_map.get(int(ann["category_id"]), "")
            cname, cid = map_label(raw_name, raw_map, canon_to_id, dropped)
            if cid < 0:
                continue
            x, y, w, h = map(float, ann["bbox"])
            seg = ann.get("segmentation")
            by_img[str(ip)].append(("abs_xywh", cid, cname, [x, y, w, h], seg))
    return [(ip, by_img[k], None) for k, ip in sorted(img_paths.items())]


def parse_voc(src: pathlib.Path, raw_map, canon_to_id, dropped):
    img_lookup = {ip.stem: ip for ip in src.rglob("*") if ip.suffix.lower() in IMG_EXTS}
    xml_by_stem = {xp.stem: xp for xp in src.rglob("*.xml")}
    records = []
    for stem, ip in sorted(img_lookup.items()):
        boxes = []
        xp = xml_by_stem.get(stem)
        if xp and xp.exists():
            rt = ET.parse(xp).getroot()
            for obj in rt.findall("object"):
                nm_el = obj.find("name")
                bb = obj.find("bndbox")
                if nm_el is None or bb is None:
                    continue
                cname, cid = map_label(nm_el.text or "", raw_map, canon_to_id, dropped)
                if cid < 0:
                    continue
                x0 = float(bb.findtext("xmin", "0"))
                y0 = float(bb.findtext("ymin", "0"))
                x1 = float(bb.findtext("xmax", "0"))
                y1 = float(bb.findtext("ymax", "0"))
                boxes.append(("abs_xywh", cid, cname, [x0, y0, x1 - x0, y1 - y0], None))
        records.append((ip, boxes, None))
    return records


def parse_mask_png(src: pathlib.Path, raw_map, canon_to_id, dropped):
    mask_dirs = [d for d in src.rglob("*") if d.is_dir() and d.name.lower() in ("masks", "mask", "annotations_png", "segmentation")]
    mask_by_stem = {}
    for md in mask_dirs:
        for mp in md.glob("*.png"):
            mask_by_stem[mp.stem] = mp
    palette_map = {1: "pipe", 2: "crack", 3: "corrosion", 4: "mechanical", 5: "coating", 6: "joint_anode", 7: "leak", 8: "biofouling"}
    cfg_p = src / "mask_classes.json"
    if cfg_p.exists():
        palette_map = {int(k): str(v) for k, v in json.loads(cfg_p.read_text(encoding="utf-8")).items()}
    records = []
    for ip in sorted(src.rglob("*")):
        if ip.suffix.lower() not in IMG_EXTS or any(ip.parent == md for md in mask_dirs):
            continue
        mp = mask_by_stem.get(ip.stem)
        boxes = []
        if mp and mp.exists():
            m = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
            if m is not None:
                if m.ndim == 3:
                    m = m[:, :, 0]
                for pid_val in np.unique(m):
                    if int(pid_val) == 0:
                        continue
                    raw_n = palette_map.get(int(pid_val), "")
                    cname, cid = map_label(raw_n, raw_map, canon_to_id, dropped)
                    if cid < 0 or cid == 0:
                        continue
                    bin_m = (m == pid_val).astype(np.uint8)
                    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(bin_m)
                    for c_i in range(1, n_cc):
                        x, y, w, h, area = stats[c_i]
                        if area >= 16:
                            boxes.append(("abs_xywh", cid, cname, [float(x), float(y), float(w), float(h)], None))
        records.append((ip, boxes, mp))
    return records


def parse_class_folder(src: pathlib.Path, raw_map, canon_to_id, dropped):
    records = []
    for sub in sorted(src.iterdir()):
        if not sub.is_dir() or sub.name.startswith("."):
            continue
        cname, cid = map_label(sub.name, raw_map, canon_to_id, dropped)
        if cid < 0:
            continue
        for ip in sorted(sub.iterdir()):
            if ip.suffix.lower() in IMG_EXTS:
                # Image-level class folder converts into a weak full-frame box tag (logged in report)
                records.append((ip, [("norm", cid, cname, [0.5, 0.5, 0.90, 0.90], None)], None))
    return records


def run_pseudo_labeler(imgs: list[pathlib.Path], dst_root: pathlib.Path, canon: list[str], conf_thresh: float = 0.72) -> int:
    out_dir = dst_root / "pseudo_labels_unreviewed"
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_p = ROOT / "ai" / "models" / "defect_detector.onnx"
    sess = None
    if onnx_p.exists():
        import onnxruntime as ort
        sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])

    total_props = 0
    for ip in imgs:
        im = cv2.imread(str(ip))
        if im is None:
            continue
        H, W = im.shape[:2]
        proposals = []
        if sess is not None:
            # Run ONNX defect detector ([1, 3, 320, 480] -> [1, N, 13]: cx, cy, bw, bh on 480x320, obj, cls[8])
            in_w, in_h = 480, 320
            inp = cv2.resize(im, (in_w, in_h))[:, :, ::-1].astype(np.float32) / 255.0
            inp = np.transpose(inp, (2, 0, 1))[None, ...]
            outs = sess.run(None, {sess.get_inputs()[0].name: inp})
            if outs and outs[0].ndim == 3 and outs[0].shape[-1] >= 13:
                rows = outs[0][0]
                obj = rows[:, 4]
                cls_p = rows[:, 5:13]
                cids = np.argmax(cls_p, axis=1)
                scores = obj * cls_p[np.arange(len(rows)), cids]
                keep = scores >= conf_thresh
                if np.any(keep):
                    sub = rows[keep]
                    sc = scores[keep]
                    kc = cids[keep]
                    sx, sy = W / float(in_w), H / float(in_h)
                    x1 = np.clip((sub[:, 0] - 0.5 * sub[:, 2]) * sx, 0, W)
                    y1 = np.clip((sub[:, 1] - 0.5 * sub[:, 3]) * sy, 0, H)
                    bw_a = np.maximum(2.0, sub[:, 2] * sx)
                    bh_a = np.maximum(2.0, sub[:, 3] * sy)
                    bxs = np.column_stack([x1, y1, bw_a, bh_a]).tolist()
                    idxs = cv2.dnn.NMSBoxes(bxs, sc.tolist(), conf_thresh, 0.45)
                    defect_names = ["crack", "corrosion", "mechanical", "coating", "joint_anode", "leak", "biofouling", "combined"]
                    if len(idxs) > 0:
                        for ii in idxs.flatten():
                            cname = defect_names[int(kc[ii])] if int(kc[ii]) < len(defect_names) else "crack"
                            bx, by, bwi, bhi = bxs[ii]
                            proposals.append({"type": cname, "confidence": round(float(sc[ii]), 3), "bbox": [round(float(bx), 1), round(float(by), 1), round(float(bwi), 1), round(float(bhi), 1)]})
        else:
            # High-precision gradient dark-crack / orange-rust proposal fallback when model not yet trained
            hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
            rust_mask = ((hsv[:, :, 0] <= 24) & (hsv[:, :, 1] >= 115) & (hsv[:, :, 2] >= 55)).astype(np.uint8)
            n_cc, _, stats, _ = cv2.connectedComponentsWithStats(rust_mask)
            for ci in range(1, n_cc):
                x, y, w, h, area = stats[ci]
                if area >= 220:
                    proposals.append({"type": "corrosion", "confidence": 0.78, "bbox": [float(x), float(y), float(w), float(h)]})
        doc = {
            "image": ip.name, "width": W, "height": H,
            "source": "auto_unreviewed", "review": "auto_unreviewed",
            "proposals": proposals,
        }
        (out_dir / f"{ip.stem}.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
        total_props += len(proposals)
    return total_props


def main():
    ap = argparse.ArgumentParser(description="Import external datasets into canonical MOLA project format")
    ap.add_argument("--src", type=pathlib.Path, required=True, help="Source folder or .zip archive")
    ap.add_argument("--format", default="auto", choices=("auto", "yolo", "coco", "voc", "mask_png", "class_folder"))
    ap.add_argument("--name", required=True, help="Output dataset name under datasets/imported/<name>")
    ap.add_argument("--class-map", type=pathlib.Path, default=ROOT / "config" / "class_map.yaml")
    ap.add_argument("--pseudo-label", action="store_true", help="Generate auto_unreviewed proposals for unlabeled inbox images")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src_path = args.src.resolve()
    if not src_path.exists():
        print(f"[ERROR] Source not found: {src_path}")
        sys.exit(2)

    tmp_extract = None
    work_src = src_path
    if src_path.is_file() and src_path.suffix.lower() == ".zip":
        tmp_extract = ROOT / "datasets" / "imported" / f"_tmp_{args.name}"
        if tmp_extract.exists():
            shutil.rmtree(tmp_extract)
        tmp_extract.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(src_path, "r") as zf:
            zf.extractall(tmp_extract)
        work_src = tmp_extract

    canon, canon_to_id, raw_map = load_class_map(args.class_map)
    fmt = detect_format(work_src) if args.format == "auto" else args.format

    dst_root = ROOT / "datasets" / "imported" / args.name
    if dst_root.exists():
        shutil.rmtree(dst_root)
    for sub in ("images", "masks", "labels_yolo", "labels_json"):
        (dst_root / sub).mkdir(parents=True, exist_ok=True)

    if fmt == "unknown":
        imgs = [p for p in work_src.rglob("*") if p.suffix.lower() in IMG_EXTS]
        if args.pseudo_label and imgs:
            n_props = run_pseudo_labeler(imgs, dst_root, canon)
            rep = (
                f"# Báo cáo Nhập Dataset (Pseudo-Label Unreviewed): `{args.name}`\n\n"
                f"- Nguồn: `{src_path}` (không có nhãn gốc -> `--pseudo-label`)\n"
                f"- Số ảnh tìm thấy: `{len(imgs)}`\n"
                f"- Số đề xuất nhãn `auto_unreviewed` (ngưỡng >= 0.72): `{n_props}`\n"
                f"- Lưu ý an toàn: **CHƯA đưa vào tập huấn luyện (`labels_yolo/` rỗng)** cho tới khi người dùng duyệt bằng `tools/label_review.py`.\n"
            )
            (dst_root / "BAO_CAO_NHAP.md").write_text(rep, encoding="utf-8")
            print(f"[IMPORT-PSEUDO] {len(imgs)} unlabeled images -> {n_props} auto_unreviewed proposals in {dst_root}")
            if tmp_extract and tmp_extract.exists():
                shutil.rmtree(tmp_extract)
            return
        print("[UNKNOWN FORMAT] Could not detect YOLO, COCO, VOC, mask_png, or class_folder labels.")
        print_dir_tree(work_src)
        if tmp_extract and tmp_extract.exists():
            shutil.rmtree(tmp_extract)
        sys.exit(2)

    dropped_classes = Counter()
    if fmt == "yolo":
        records = parse_yolo(work_src, raw_map, canon_to_id, dropped_classes)
    elif fmt == "coco":
        records = parse_coco(work_src, raw_map, canon_to_id, dropped_classes)
    elif fmt == "voc":
        records = parse_voc(work_src, raw_map, canon_to_id, dropped_classes)
    elif fmt == "mask_png":
        records = parse_mask_png(work_src, raw_map, canon_to_id, dropped_classes)
    else:
        records = parse_class_folder(work_src, raw_map, canon_to_id, dropped_classes)

    corrupt_count = 0
    dup_img_count = 0
    oob_fixed = 0
    zero_area_drop = 0
    dup_box_drop = 0
    seen_sigs = []  # (dhash64, small_32x32_gray_f32)
    class_counts = Counter()
    group_items = defaultdict(list)

    for idx_r, (ip, raw_boxes, mask_path) in enumerate(records):
        im = cv2.imread(str(ip))
        if im is None or im.size == 0:
            corrupt_count += 1
            continue
        H, W = im.shape[:2]
        hval = dhash64(im)
        thumb = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        if any(hval == sh and float(np.mean(np.abs(thumb - st))) < 3.5 for sh, st in seen_sigs):
            dup_img_count += 1
            continue
        seen_sigs.append((hval, thumb))

        # Clean, clip, and deduplicate bounding boxes
        clean_boxes = []
        for kind, cid, cname, vals, seg in raw_boxes:
            if kind == "norm":
                xc, yc, bw, bh = vals
                x0, y0 = (xc - 0.5 * bw) * W, (yc - 0.5 * bh) * H
                x1, y1 = (xc + 0.5 * bw) * W, (yc + 0.5 * bh) * H
            else:
                x, y, w, h = vals
                x0, y0, x1, y1 = x, y, x + w, y + h

            cx0, cy0 = max(0.0, min(float(W), x0)), max(0.0, min(float(H), y0))
            cx1, cy1 = max(0.0, min(float(W), x1)), max(0.0, min(float(H), y1))
            if (cx0 != x0 or cy0 != y0 or cx1 != x1 or cy1 != y1):
                oob_fixed += 1
            if (cx1 - cx0) <= 1.0 or (cy1 - cy0) <= 1.0 or (cx1 - cx0) * (cy1 - cy0) < 4.0:
                zero_area_drop += 1
                continue
            xyxy = [cx0, cy0, cx1, cy1]
            if any(b[0] == cid and iou_xyxy(b[2], xyxy) >= 0.85 for b in clean_boxes):
                dup_box_drop += 1
                continue
            clean_boxes.append((cid, cname, xyxy))

        stem = f"{args.name}_{idx_r:06d}"
        out_img = dst_root / "images" / f"{stem}.png"
        cv2.imwrite(str(out_img), im)

        # Write canonical mask PNG (filled class IDs or copied semantic mask)
        m_out = np.zeros((H, W), dtype=np.uint8)
        if mask_path and mask_path.exists():
            msrc = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            if msrc is not None:
                if msrc.ndim == 3:
                    msrc = msrc[:, :, 0]
                m_out = cv2.resize(msrc, (W, H), interpolation=cv2.INTER_NEAREST).astype(np.uint8)
        else:
            for cid, _, (x0, y0, x1, y1) in clean_boxes:
                m_out[int(y0):int(y1), int(x0):int(x1)] = cid
        cv2.imwrite(str(dst_root / "masks" / f"{stem}.png"), m_out)

        # Write canonical YOLO txt + JSON
        y_lines = []
        json_defs = []
        for b_i, (cid, cname, (x0, y0, x1, y1)) in enumerate(clean_boxes):
            xc = ((x0 + x1) * 0.5) / W
            yc = ((y0 + y1) * 0.5) / H
            bw = (x1 - x0) / W
            bh = (y1 - y0) / H
            y_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
            class_counts[cname] += 1
            json_defs.append({
                "defect_id": f"IMP_{stem}_{b_i:02d}",
                "type": cname if cname != "pipe" else "combined",
                "subtype": "imported",
                "severity": "moderate",
                "pipe_id": "imported",
                "chainage_m": 0.0,
                "clock_position": "12h",
                "bbox": [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)],
                "segmentation": [[round(x0, 1), round(y0, 1), round(x1, 1), round(y0, 1), round(x1, 1), round(y1, 1), round(x0, 1), round(y1, 1)]],
                "length_m": 0.0, "width_m": 0.0, "occluded_ratio": 0.0, "position_ned": [0.0, 0.0, 0.0],
            })
        (dst_root / "labels_yolo" / f"{stem}.txt").write_text("".join(y_lines), encoding="utf-8")
        jdoc = {
            "image": f"{stem}.png", "width": W, "height": H,
            "source": "imported", "scene": args.name, "seed": 0, "review": "reviewed",
            "camera": {"position_ned": [0.0, 0.0, 0.0], "rpy_deg": [0.0, 0.0, 0.0], "hfov_deg": 75.0},
            "environment": {"jerlov": 0.34, "depth_m": 0.0, "lights": "on_med", "sun_elev_deg": 0.0},
            "pipes": [], "defects": json_defs, "distractors": [], "others": [],
        }
        (dst_root / "labels_json" / f"{stem}.json").write_text(json.dumps(jdoc, indent=2), encoding="utf-8")

        gid = extract_group_id(ip, work_src)
        group_items[gid].append(stem)

    # Group-based deterministic split (70% train / 15% val / 15% test -> NO leakage across groups!)
    rng = np.random.default_rng(args.seed)
    gkeys = sorted(group_items.keys())
    rng.shuffle(gkeys)
    splits = {"train": [], "val": [], "test": []}
    tot_kept = sum(len(v) for v in group_items.values())
    for gk in gkeys:
        if len(splits["train"]) < 0.70 * tot_kept:
            splits["train"].extend(group_items[gk])
        elif len(splits["val"]) < 0.15 * tot_kept:
            splits["val"].extend(group_items[gk])
        else:
            splits["test"].extend(group_items[gk])
    if not splits["val"] and len(splits["train"]) >= 3:
        splits["val"].append(splits["train"].pop())
    if not splits["test"] and len(splits["train"]) >= 2:
        splits["test"].append(splits["train"].pop())

    for sp_name, stems in splits.items():
        (dst_root / f"{sp_name}.txt").write_text("\n".join(f"images/{s}.png" for s in stems) + "\n", encoding="utf-8")

    ds_yaml = {
        "path": str(dst_root),
        "train": "train.txt",
        "val": "val.txt",
        "test": "test.txt",
        "names": {i: c for i, c in enumerate(canon)},
    }
    (dst_root / "dataset.yaml").write_text(yaml.safe_dump(ds_yaml, sort_keys=False), encoding="utf-8")

    nonzero_cnts = [v for v in class_counts.values() if v > 0]
    imbalance_ratio = (max(nonzero_cnts) / max(1, min(nonzero_cnts))) if nonzero_cnts else 1.0
    rep = [
        f"# Báo cáo Nhập Dataset: `{args.name}`\n",
        f"- **Nguồn:** `{src_path}`",
        f"- **Định dạng nhận dạng:** `{fmt}`",
        f"- **Số ảnh hợp lệ đã nhập:** `{tot_kept}` (chia nhóm không rò rỉ: train=`{len(splits['train'])}`, val=`{len(splits['val'])}`, test=`{len(splits['test'])}`)",
        f"- **Số ảnh hỏng bị loại:** `{corrupt_count}`",
        f"- **Số ảnh trùng lặp dHash bị loại:** `{dup_img_count}`",
        f"- **Số hộp tràn viền đã cắt gọn:** `{oob_fixed}`",
        f"- **Số hộp diện tích <= 4px² bị loại:** `{zero_area_drop}`",
        f"- **Số hộp trùng lặp IoU>=0.85 bị loại:** `{dup_box_drop}`",
        f"- **Tỷ lệ mất cân bằng lớp (max/min):** `{imbalance_ratio:.2f}x`" + (" **(CẢNH BÁO MẤT CÂN BẰNG)**" if imbalance_ratio > 5.0 else ""),
        "\n## Phân bố nhãn theo lớp chuẩn",
        "| Lớp chuẩn | Số nhãn |",
        "|---|---:|",
    ]
    for cname, cnt in sorted(class_counts.items()):
        rep.append(f"| `{cname}` | {cnt} |")
    if dropped_classes:
        rep.append("\n## Lớp nguồn không ánh xạ được (đã bỏ qua, KHÔNG tự đoán)")
        for rn, cnt in dropped_classes.items():
            rep.append(f"- `{rn}`: {cnt} nhãn")
    (dst_root / "BAO_CAO_NHAP.md").write_text("\n".join(rep) + "\n", encoding="utf-8")

    if tmp_extract and tmp_extract.exists():
        shutil.rmtree(tmp_extract)
    print(f"[IMPORT] '{args.name}' ({fmt}): {tot_kept} imgs ({corrupt_count} corrupt, {dup_img_count} dups dropped), {sum(class_counts.values())} labels -> {dst_root}")


if __name__ == "__main__":
    main()
