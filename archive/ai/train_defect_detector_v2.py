#!/usr/bin/env python3
"""
Defect detector v2: same network and ONNX layout as train_defect_detector.py, but trained and scored
on labels that are *actually visible in the image*.

The v1 dataset boxes come from projecting 3D ground truth, filtered only by a distance rule
(dist < 5 - 4*jerlov). Measured on the frames (tools/compute_label_visibility.py), half of all boxes have
Lab contrast < 1.4 against the host pipe, i.e. nothing to see. v1 was therefore trained to fire on
empty water and scored against invisible targets.

Visible rule (per defect, measured on the RGB frame):
    contrast >= --min-contrast   (Lab distance, polygon interior vs host-pipe ring)
    luma_in  >= --min-luma
    chroma_host >= --min-chroma  (host pipe is coloured, not grey haze / light-cone edge)
    own_px > 0                   (the defect entity is present in the segmentation camera)
    max(bbox side) >= --min-side px at 1200x800

Outputs go to ai/v2/ and ai/models/defect_detector_v2.onnx; v1 files are left untouched.

  python ai/train_defect_detector_v2.py --epochs 40
  python ai/train_defect_detector_v2.py --eval-only --weights-init ai/models/defect_detector.pt --tag v1_on_visible
"""
import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ai"))
import train_defect_detector as v1  # noqa: E402


def load_visible(ds_dir: pathlib.Path, a) -> dict:
    vis = {}
    kept = total = 0
    p = ds_dir / "visibility.jsonl"
    if not p.exists():
        raise SystemExit(f"{p} missing: run tools/compute_label_visibility.py first")
    for line in p.open(encoding="utf-8"):
        r = json.loads(line)
        boxes = []
        for d in r["defects"]:
            total += 1
            cname = v1.CLASS_ALIAS.get(d.get("type", ""), d.get("type", ""))
            cid = v1.CLASS_NAME_TO_ID.get(cname)
            if cid is None:
                continue
            bx, by, bw, bh = d["bbox"]
            if (d.get("contrast", 0) >= a.min_contrast and d.get("luma_in", 0) >= a.min_luma
                    and d.get("chroma_host", 0) >= a.min_chroma and d.get("own_px", 0) > 0
                    and max(bw, bh) >= a.min_side):
                boxes.append([float(cid), (bx + 0.5 * bw) / 1200.0, (by + 0.5 * bh) / 800.0, bw / 1200.0, bh / 800.0])
                kept += 1
        vis[pathlib.Path(r["image"]).stem] = boxes
    print(f"[V2] image-visible labels: {kept}/{total} ({100.0 * kept / max(1, total):.1f}%)", flush=True)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=pathlib.Path, default=ROOT / "datasets" / "pipeline_v2")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--min-contrast", type=float, default=6.0)
    ap.add_argument("--min-luma", type=float, default=35.0)
    ap.add_argument("--min-chroma", type=float, default=12.0)
    ap.add_argument("--min-side", type=float, default=20.0)
    ap.add_argument("--weights-init", type=pathlib.Path, default=None)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--tag", default="v2")
    a = ap.parse_args()

    vis = load_visible(a.dataset, a)
    orig_gather = v1.gather_entries

    def gather(ds_dir, split_txt, *args, **kw):
        entries = orig_gather(ds_dir, split_txt, *args, **kw)
        if pathlib.Path(ds_dir).resolve() != a.dataset.resolve():
            return entries
        out = []
        for e in entries:
            stem = pathlib.Path(e[0]).stem
            out.append((e[0], e[1], e[2], vis.get(stem, [])))
        n = sum(len(e[3]) for e in out)
        print(f"[V2] {split_txt}: {len(out)} images, {n} visible boxes, "
              f"{sum(1 for e in out if e[3])} images with >=1 box", flush=True)
        return out

    v1.gather_entries = gather
    out_dir = ROOT / "ai" / a.tag
    onnx_out = ROOT / "ai" / "models" / ("defect_detector_v2.onnx" if not a.eval_only else f"_eval_{a.tag}.onnx")
    argv = ["train_defect_detector.py", "--dataset", str(a.dataset), "--out-dir", str(out_dir),
            "--onnx-out", str(onnx_out), "--epochs", str(a.epochs)]
    if a.weights_init:
        argv += ["--weights-init", str(a.weights_init)]
    if a.eval_only:
        argv += ["--eval-only"]
    sys.argv = argv
    np.random.seed(42)
    v1.main()


if __name__ == "__main__":
    main()
