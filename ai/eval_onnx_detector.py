#!/usr/bin/env python3
"""
Score any defect-detector ONNX ([1,3,H,W] -> [1,N,13]) the way the C++ runtime uses it, on the
image-visible test labels. One evaluator for v1, v2 and v3, so the numbers are comparable.

Decode = simulation/mola_standalone/onnx_detector.h: plain resize to the model's input size, RGB/255,
score = objectness * best class score, class-agnostic NMS at IoU 0.45.

  mAP50      mean over classes of AP at IoU 0.5 (all-point interpolation), detections down to score 0.01
  P, R, F1   at --conf (default 0.28, the runtime default), a match needs IoU >= 0.5 and the right class
  best_F1    best F1 over all score thresholds, with that threshold

  python ai/eval_onnx_detector.py ai/models/defect_detector.onnx ai/models/defect_detector_v3.onnx
"""
import argparse
import json
import pathlib

import cv2
import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parents[1]
CLASSES = ["crack", "corrosion", "mechanical", "coating", "joint_anode", "leak", "biofouling", "combined"]


def iou_one_to_many(b, bs):
    ix0, iy0 = np.maximum(b[0], bs[:, 0]), np.maximum(b[1], bs[:, 1])
    ix1, iy1 = np.minimum(b[2], bs[:, 2]), np.minimum(b[3], bs[:, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    ua = (b[2] - b[0]) * (b[3] - b[1]) + (bs[:, 2] - bs[:, 0]) * (bs[:, 3] - bs[:, 1]) - inter
    return inter / np.maximum(ua, 1e-6)


def decode(pred, min_score, nms_iou=0.45, max_det=100):
    """pred [N,13] in input pixels -> [K,6] x0,y0,x1,y1,score,cls in normalised coords is done by caller."""
    cls = pred[:, 5:13].argmax(1)
    sc = pred[:, 4] * pred[np.arange(len(pred)), 5 + cls]
    keep = sc >= min_score
    pred, cls, sc = pred[keep], cls[keep], sc[keep]
    order = np.argsort(-sc)[:2000]
    pred, cls, sc = pred[order], cls[order], sc[order]
    boxes = np.stack([pred[:, 0] - pred[:, 2] / 2, pred[:, 1] - pred[:, 3] / 2,
                      pred[:, 0] + pred[:, 2] / 2, pred[:, 1] + pred[:, 3] / 2], 1)
    out, sup = [], np.zeros(len(boxes), bool)
    for i in range(len(boxes)):
        if sup[i]:
            continue
        out.append((*boxes[i], sc[i], cls[i]))
        if len(out) >= max_det:
            break
        sup[i + 1:] |= iou_one_to_many(boxes[i], boxes[i + 1:]) > nms_iou
    return np.array(out, np.float32).reshape(-1, 6)


def average_precision(tp, n_gt):
    if n_gt == 0:
        return None
    if len(tp) == 0:
        return 0.0
    ctp = np.cumsum(tp)
    rec = ctp / n_gt
    prec = ctp / (np.arange(len(tp)) + 1)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[1.0], prec, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).sum())


def evaluate(onnx_path, data, split, conf, limit):
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    inp = sess.get_inputs()[0]
    H, W = int(inp.shape[2]), int(inp.shape[3])
    imgs = sorted((data / "images" / split).glob("*.jpg"))
    if limit:
        imgs = imgs[:limit]
    recs = []       # (score, cls, is_tp)
    n_gt = np.zeros(len(CLASSES), int)
    for p in imgs:
        im = cv2.imread(str(p))
        x = cv2.resize(im, (W, H), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].transpose(2, 0, 1)
        x = np.ascontiguousarray(x, np.float32)[None] / 255.0
        det = decode(sess.run(None, {inp.name: x})[0][0], 0.01)
        det[:, [0, 2]] /= W
        det[:, [1, 3]] /= H
        lab_p = data / "labels" / split / (p.stem + ".txt")
        gt = np.loadtxt(str(lab_p), ndmin=2, dtype=np.float32) if lab_p.exists() and lab_p.stat().st_size else np.zeros((0, 5), np.float32)
        gt_box = np.stack([gt[:, 1] - gt[:, 3] / 2, gt[:, 2] - gt[:, 4] / 2, gt[:, 1] + gt[:, 3] / 2, gt[:, 2] + gt[:, 4] / 2], 1)
        gt_cls = gt[:, 0].astype(int)
        for c in gt_cls:
            n_gt[c] += 1
        used = np.zeros(len(gt), bool)
        for d in det:                       # already sorted by score
            c, tp = int(d[5]), 0
            cand = np.where((gt_cls == c) & ~used)[0]
            if len(cand):
                ious = iou_one_to_many(d[:4], gt_box[cand])
                j = int(ious.argmax())
                if ious[j] >= 0.5:
                    used[cand[j]] = True
                    tp = 1
            recs.append((float(d[4]), c, tp))
    recs = np.array(recs, np.float64).reshape(-1, 3)
    recs = recs[np.argsort(-recs[:, 0])]
    per_class = {}
    for c, name in enumerate(CLASSES):
        ap = average_precision(recs[recs[:, 1] == c][:, 2], n_gt[c])
        per_class[name] = {"n_gt": int(n_gt[c]), "AP50": None if ap is None else round(ap, 4)}
    aps = [v["AP50"] for v in per_class.values() if v["AP50"] is not None]
    total_gt = int(n_gt.sum())

    def prf(thr):
        sel = recs[recs[:, 0] >= thr]
        tp = float(sel[:, 2].sum())
        p = tp / max(1, len(sel))
        r = tp / max(1, total_gt)
        return p, r, 2 * p * r / max(1e-9, p + r)

    p, r, f1 = prf(conf)
    ctp = np.cumsum(recs[:, 2])
    f1_all = 2 * ctp / (np.arange(len(recs)) + 1 + total_gt) if len(recs) else np.array([0.0])
    k = int(f1_all.argmax())
    return {"model": pathlib.Path(onnx_path).name, "input": [W, H], "split": split, "images": len(imgs), "gt_boxes": total_gt,
            "mAP50": round(float(np.mean(aps)) if aps else 0.0, 4),
            f"P@{conf}": round(p, 4), f"R@{conf}": round(r, 4), f"F1@{conf}": round(f1, 4),
            "best_F1": round(float(f1_all[k]), 4), "best_F1_score_thr": round(float(recs[k, 0]), 3) if len(recs) else None,
            "per_class": per_class}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", type=pathlib.Path)
    ap.add_argument("--data", type=pathlib.Path, default=None,
                    help="prepared dataset from train_defect_detector_v3.py prepare (default: <datasets/pipeline_v2>_vis)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--conf", type=float, default=0.28)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "ai" / "detector_comparison.json")
    a = ap.parse_args()
    if a.data is None:
        ds = (ROOT / "datasets" / "pipeline_v2").resolve()
        a.data = ds.parent / (ds.name + "_vis")
    results = []
    for m in a.models:
        r = evaluate(m, a.data, a.split, a.conf, a.limit)
        results.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "per_class"}), flush=True)
    a.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
