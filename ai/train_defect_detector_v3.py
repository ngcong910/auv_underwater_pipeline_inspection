#!/usr/bin/env python3
"""
Defect detector v3: pretrained YOLOv8 fine-tuned on image-visible labels, exported to the same
ONNX layout the C++ runtime reads ([1, N, 13] = cx, cy, w, h in input pixels, objectness, 8 class scores).

Why v3: v1/v2 use a small network trained from scratch at 480x320. With only ~11k visible boxes, most of
them 8-30 px at that size, it does not get past mAP50 ~0.08. v3 starts from COCO weights and works at
960x640, where the smallest kept defect is ~16 px.

Needs: pip install ultralytics   (AGPL-3.0; the exported ONNX is only loaded by onnxruntime)

  python tools/compute_label_visibility.py            # once, writes visibility.jsonl
  python ai/train_defect_detector_v3.py prepare       # resized JPEG + YOLO txt dataset
  python ai/train_defect_detector_v3.py train --epochs 60
  python ai/train_defect_detector_v3.py export
  python ai/eval_onnx_detector.py ai/models/defect_detector_v3.onnx
"""
import argparse
import concurrent.futures
import json
import os
import pathlib
import random

ROOT = pathlib.Path(__file__).resolve().parents[1]
CLASSES = ["crack", "corrosion", "mechanical", "coating", "joint_anode", "leak", "biofouling", "combined"]
SRC_W, SRC_H = 1200, 800


def class_maps():
    import sys
    sys.path.insert(0, str(ROOT / "ai"))
    import train_defect_detector as v1
    return v1.CLASS_ALIAS, v1.CLASS_NAME_TO_ID


def visible_boxes(ds: pathlib.Path, a) -> dict:
    """stem -> list of (cls, cx, cy, w, h) normalised, using the same rule as v2."""
    alias, name_to_id = class_maps()
    p = ds / "visibility.jsonl"
    if not p.exists():
        raise SystemExit(f"{p} missing: run tools/compute_label_visibility.py first")
    out = {}
    for line in p.open(encoding="utf-8"):
        r = json.loads(line)
        boxes = []
        for d in r["defects"]:
            cid = name_to_id.get(alias.get(d.get("type", ""), d.get("type", "")))
            if cid is None:
                continue
            bx, by, bw, bh = d["bbox"]
            if (d.get("contrast", 0) >= a.min_contrast and d.get("luma_in", 0) >= a.min_luma
                    and d.get("chroma_host", 0) >= a.min_chroma and d.get("own_px", 0) > 0
                    and max(bw, bh) >= a.min_side):
                x0, y0 = max(0.0, bx), max(0.0, by)
                x1, y1 = min(SRC_W, bx + bw), min(SRC_H, by + bh)
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue
                boxes.append((cid, (x0 + x1) / 2 / SRC_W, (y0 + y1) / 2 / SRC_H, (x1 - x0) / SRC_W, (y1 - y0) / SRC_H))
        out[pathlib.Path(r["image"]).stem] = boxes
    return out


def _convert(job):
    import cv2
    src, dst, w, h = job
    if os.path.exists(dst):
        return True
    im = cv2.imread(src)
    if im is None:
        return False
    im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
    return bool(cv2.imwrite(dst, im, [cv2.IMWRITE_JPEG_QUALITY, 92]))


def default_out(ds: pathlib.Path) -> pathlib.Path:
    return ds.resolve().parent / (ds.resolve().name + "_vis")


def cmd_prepare(a):
    ds, out = a.dataset, a.out or default_out(a.dataset)
    vis = visible_boxes(ds, a)
    jobs, stats, pos, neg = [], {}, [], []
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        n_img = n_box = 0
        for rel in (ds / f"{split}.txt").read_text(encoding="utf-8").split():
            stem = pathlib.Path(rel).stem
            boxes = vis.get(stem, [])
            (out / "labels" / split / f"{stem}.txt").write_text(
                "".join(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for c, cx, cy, w, h in boxes), encoding="utf-8")
            jobs.append((str(ds / "images" / f"{stem}.png"), str(out / "images" / split / f"{stem}.jpg"), a.width, a.height))
            if split == "train":
                (pos if boxes else neg).append((out / "images" / split / f"{stem}.jpg").as_posix())
            n_img += 1
            n_box += len(boxes)
        stats[split] = (n_img, n_box)
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
        ok = sum(ex.map(_convert, jobs, chunksize=64))
    # Train list: every frame with a visible defect + neg_ratio times as many empty frames
    # (73% of frames are empty; using them all only makes each epoch slower).
    random.Random(42).shuffle(neg)
    keep = pos + neg[: int(len(pos) * a.neg_ratio)]
    (out / "train_balanced.txt").write_text("\n".join(sorted(keep)) + "\n", encoding="utf-8")
    print(f"[V3] train_balanced.txt: {len(pos)} with defects + {len(keep) - len(pos)} empty")
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    (out / "dataset.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: train_balanced.txt\nval: images/val\ntest: images/test\nnames:\n{names}\n", encoding="utf-8")
    print(f"[V3] {ok}/{len(jobs)} images -> {out}")
    for s, (ni, nb) in stats.items():
        print(f"[V3] {s}: {ni} images, {nb} visible boxes")


def cmd_train(a):
    import torch
    from ultralytics import YOLO
    out = a.out or default_out(a.dataset)
    if torch.cuda.is_available() and 0.0 < a.vram_frac < 1.0:
        # Hard cap: if training would need more, it stops with an out-of-memory error instead of pushing the
        # whole GPU into overcommit (which crashed the display driver once on a 12 GB card shared with other apps).
        torch.cuda.set_per_process_memory_fraction(a.vram_frac)
    last = ROOT / "ai" / "runs" / "v3" / "weights" / "last.pt"
    if a.resume and last.exists():
        YOLO(str(last)).train(resume=True, batch=a.batch, workers=a.workers)
        return
    model = YOLO(a.model)
    model.train(data=str(out / "dataset.yaml"), epochs=a.epochs, imgsz=a.width, batch=a.batch, device=a.device,
                workers=a.workers, project=str(ROOT / "ai" / "runs"), name="v3", exist_ok=True, seed=42,
                patience=20, cos_lr=True, close_mosaic=10, fliplr=0.5, flipud=0.0, hsv_h=0.01, hsv_s=0.4, hsv_v=0.3,
                scale=0.4, translate=0.1, mosaic=1.0, plots=True, cache=a.cache)


def cmd_export(a):
    import torch
    from ultralytics import YOLO
    weights = a.weights or (ROOT / "ai" / "runs" / "v3" / "weights" / "best.pt")
    net = YOLO(str(weights)).model.float().fuse().eval()
    for m in net.modules():
        if hasattr(m, "export"):
            m.export = True
            m.format = "onnx"

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            y = self.m(x)
            y = y[0] if isinstance(y, (tuple, list)) else y      # [1, 4+nc, N], xywh in input pixels
            y = y.transpose(1, 2)
            return torch.cat([y[..., :4], torch.ones_like(y[..., :1]), y[..., 4:]], dim=-1)

    wrap = Wrap(net).eval()
    dummy = torch.zeros(1, 3, a.height, a.width)
    with torch.no_grad():
        shape = tuple(wrap(dummy).shape)
    assert len(shape) == 3 and shape[2] == 5 + len(CLASSES), shape
    a.onnx_out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(wrap, dummy, str(a.onnx_out), opset_version=17, input_names=["image"], output_names=["pred"],
                      do_constant_folding=True)
    print(f"[V3] exported {a.onnx_out} input [1,3,{a.height},{a.width}] output {list(shape)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "train", "export"])
    ap.add_argument("--dataset", type=pathlib.Path, default=ROOT / "datasets" / "pipeline_v2")
    ap.add_argument("--out", type=pathlib.Path, default=None, help="prepared dataset dir (default: <dataset>_vis)")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=640)
    ap.add_argument("--min-contrast", type=float, default=6.0)
    ap.add_argument("--min-luma", type=float, default=35.0)
    ap.add_argument("--min-chroma", type=float, default=12.0)
    ap.add_argument("--min-side", type=float, default=20.0)
    ap.add_argument("--neg-ratio", type=float, default=1.0, help="empty train frames per frame with a defect")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--resume", action="store_true", help="continue from ai/runs/v3/weights/last.pt")
    ap.add_argument("--vram-frac", type=float, default=0.5, help="max share of GPU memory this process may use")
    ap.add_argument("--cache", default=False)
    ap.add_argument("--weights", type=pathlib.Path, default=None)
    ap.add_argument("--onnx-out", type=pathlib.Path, default=ROOT / "ai" / "models" / "defect_detector_v3.onnx")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "train": cmd_train, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    main()
