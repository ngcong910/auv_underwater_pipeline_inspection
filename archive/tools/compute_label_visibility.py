#!/usr/bin/env python3
"""
Image-based visibility score for every defect label in datasets/pipeline_v2.

Why: labels are projected from the 3D ground truth, so a defect gets a box even when the rendered
image shows nothing there (too dark, too far, hidden by turbidity). Training on those boxes teaches
the detector to fire on empty water. The geometric rule in train_defect_detector.py
(distance < 5 - 4*jerlov) ignores where the lights actually point.

For each defect this script measures, on the real RGB frame:
  luma_in    mean luminance inside the defect polygon (0..255)
  contrast   colour distance between polygon interior and a surrounding ring (Lab, deltaE-like)
  texture    std of luminance inside the polygon (after 3x3 blur, so marine-snow speckle counts less)
  area_px    polygon area in pixels
and writes datasets/pipeline_v2/visibility.jsonl: one line per image.

Usage:
  python tools/compute_label_visibility.py [--dataset datasets/pipeline_v2] [--workers 12]
"""
import argparse
import concurrent.futures
import json
import pathlib

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def score_image(args):
    img_p, json_p = args
    try:
        doc = json.loads(json_p.read_text(encoding="utf-8"))
    except Exception:
        return None
    defects = doc.get("defects", [])
    out = {"image": doc.get("image", img_p.name), "jerlov": doc.get("environment", {}).get("jerlov"),
           "lights": doc.get("environment", {}).get("lights"), "defects": []}
    if not defects:
        return out
    im = cv2.imread(str(img_p))
    if im is None:
        return None
    H, W = im.shape[:2]
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    luma = cv2.GaussianBlur(lab[:, :, 0], (3, 3), 0)
    segim = cv2.imread(str(img_p.parent.parent / "seg" / img_p.name), cv2.IMREAD_UNCHANGED)
    if segim is not None and segim.shape[:2] != (H, W):
        segim = None
    cam = np.array(doc.get("camera", {}).get("position_ned", [0, 0, 0]), dtype=np.float64)
    for d in defects:
        bx, by, bw, bh = [float(v) for v in d["bbox"]]
        pad = int(max(6, 0.6 * max(bw, bh)))
        x0, y0 = max(0, int(bx) - pad), max(0, int(by) - pad)
        x1, y1 = min(W, int(bx + bw) + pad + 1), min(H, int(by + bh) + pad + 1)
        rec = {"defect_id": d.get("defect_id"), "type": d.get("type"), "severity": d.get("severity"),
               "bbox": [round(bx, 1), round(by, 1), round(bw, 1), round(bh, 1)],
               "dist_m": round(float(np.linalg.norm(np.array(d.get("position_ned", cam)) - cam)), 2),
               "occluded": d.get("occluded_ratio", 0.0)}
        if x1 - x0 < 4 or y1 - y0 < 4:
            rec.update(luma_in=0.0, contrast=0.0, texture=0.0, area_px=0)
            out["defects"].append(rec)
            continue
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        segs = d.get("segmentation") or []
        drew = False
        for seg in segs:
            pts = np.array(seg, dtype=np.float32).reshape(-1, 2)
            if len(pts) >= 3:
                pts = (pts - [x0, y0]).round().astype(np.int32)
                cv2.fillPoly(mask, [pts], 255)
                drew = True
        if not drew:
            cv2.rectangle(mask, (int(bx) - x0, int(by) - y0), (int(bx + bw) - x0, int(by + bh) - y0), 255, -1)
        k = max(3, int(0.35 * max(bw, bh)) | 1)
        ring = cv2.dilate(mask, np.ones((k, k), np.uint8)) & ~cv2.dilate(mask, np.ones((3, 3), np.uint8))
        inside = mask > 0
        outside = ring > 0
        if segim is not None:
            # Compare against the host pipe surface only: drop water/seabed (ids 0, 2), marine snow (65534)
            # and the defect's own entity, otherwise a box on the pipe silhouette scores as "high contrast".
            sc = segim[y0:y1, x0:x1]
            ids_in, cnt_in = np.unique(sc[inside], return_counts=True)
            own = int(ids_in[np.argmax(cnt_in)]) if len(ids_in) else -1
            host = outside & (sc != 0) & (sc != 2) & (sc != 65534) & (sc != own)
            if int(host.sum()) >= 6:
                outside = host
            rec["own_px"] = int(((sc == own) & inside).sum()) if own not in (0, 2, 65534, -1) else 0
        n_in, n_out = int(inside.sum()), int(outside.sum())
        if n_in < 6 or n_out < 6:
            rec.update(luma_in=0.0, contrast=0.0, texture=0.0, area_px=n_in)
            out["defects"].append(rec)
            continue
        crop = lab[y0:y1, x0:x1]
        m_in = crop[inside].mean(axis=0)
        m_out = crop[outside].mean(axis=0)
        rec.update(luma_in=round(float(m_in[0]), 1),
                   chroma_in=round(float(np.hypot(m_in[1] - 128.0, m_in[2] - 128.0)), 1),
                   chroma_host=round(float(np.hypot(m_out[1] - 128.0, m_out[2] - 128.0)), 1),
                   contrast=round(float(np.linalg.norm(m_in - m_out)), 2),
                   texture=round(float(luma[y0:y1, x0:x1][inside].std()), 2),
                   area_px=n_in)
        out["defects"].append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=pathlib.Path, default=ROOT / "datasets" / "pipeline_v2")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    jsons = sorted((a.dataset / "labels_json").glob("*.json"))
    if a.limit:
        jsons = jsons[:: max(1, len(jsons) // a.limit)]
    jobs = [(a.dataset / "images" / (j.stem + ".png"), j) for j in jsons]
    out_p = a.dataset / "visibility.jsonl"
    n = nd = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex, out_p.open("w", encoding="utf-8") as f:
        for r in ex.map(score_image, jobs, chunksize=32):
            if r is None:
                continue
            f.write(json.dumps(r) + "\n")
            n += 1
            nd += len(r["defects"])
            if n % 2000 == 0:
                print(f"[VIS] {n}/{len(jobs)} images, {nd} defects", flush=True)
    print(f"[VIS] done: {n} images, {nd} defects -> {out_p}")


if __name__ == "__main__":
    main()
