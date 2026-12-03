#!/usr/bin/env python3
"""Evaluate autonomous pipeline defect detections against ground truth YAML.

Computes honest 1-to-1 matched Precision, Recall, F1, and Mean 3D Position Error
per defect class (crack, corrosion, wear) and overall (class-aware & localization-only).

Usage:
    python tools/evaluate_inspection.py [--gt config/defects_ground_truth.yaml]
                                        [--report reports/inspection_report.json]
                                        [--threshold 0.85]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import yaml


REPO_ROOT = Path(__file__).resolve().parent.parent


def dist3(a: List[float], b: List[float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def dist2_xy(a: List[float], b: List[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def greedy_match(
    gts: List[Dict], dets: List[Dict], threshold: float, require_same_class: bool
) -> Tuple[List[Tuple[Dict, Dict, float]], List[Dict], List[Dict]]:
    """Optimal greedy nearest-neighbor 1-to-1 matching within threshold (meters, 3D)."""
    pairs = []
    for gi, g in enumerate(gts):
        for di, d in enumerate(dets):
            if require_same_class and g["type"] != d["type"]:
                continue
            err = dist3(g["position_ned"], d["position_ned"])
            if err <= threshold:
                pairs.append((err, gi, di))
    pairs.sort(key=lambda x: x[0])

    used_g = set()
    used_d = set()
    matches = []
    for err, gi, di in pairs:
        if gi in used_g or di in used_d:
            continue
        used_g.add(gi)
        used_d.add(di)
        matches.append((gts[gi], dets[di], err))

    unmatched_gt = [g for i, g in enumerate(gts) if i not in used_g]
    unmatched_det = [d for i, d in enumerate(dets) if i not in used_d]
    return matches, unmatched_gt, unmatched_det


def prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def evaluate(gt_path: Path, rep_path: Path, threshold: float) -> None:
    gt_doc = yaml.safe_load(gt_path.read_text(encoding="utf-8"))
    rep_doc = json.loads(rep_path.read_text(encoding="utf-8"))

    gts = gt_doc["defects"]
    dets = rep_doc.get("detections", [])

    print("=" * 78)
    print(f"INSPECTION EVALUATION  |  threshold = {threshold:.2f} m (3D NED)")
    print(
        f"Duration: {rep_doc.get('duration_s', 0):.1f} s  |  "
        f"Inspected: {rep_doc.get('pipe_inspected_m', 0):.1f} / {rep_doc.get('pipe_total_m', 0):.1f} m "
        f"({100.0 * rep_doc.get('pipe_inspected_m', 0) / max(1e-6, rep_doc.get('pipe_total_m', 1)):.1f}%)"
    )
    print(f"Ground truth defects: {len(gts)}  |  Confirmed detections: {len(dets)}")
    print("-" * 78)
    print(f"{'Class':<14} {'GT':>4} {'Det':>4} {'TP':>4} {'FP':>4} {'FN':>4} {'Prec':>7} {'Rec':>7} {'F1':>7} {'MeanErr(m)':>11}")
    print("-" * 78)

    for cls in ("crack", "corrosion", "wear"):
        g_c = [g for g in gts if g["type"] == cls]
        d_c = [d for d in dets if d["type"] == cls]
        m, u_g, u_d = greedy_match(g_c, d_c, threshold, require_same_class=True)
        tp, fp, fn = len(m), len(u_d), len(u_g)
        p, r, f1 = prf(tp, fp, fn)
        err_str = f"{sum(x[2] for x in m) / tp:.3f}" if tp > 0 else "N/A"
        print(f"{cls:<14} {len(g_c):>4} {len(d_c):>4} {tp:>4} {fp:>4} {fn:>4} {p*100:>6.1f}% {r*100:>6.1f}% {f1*100:>6.1f}% {err_str:>11}")

    m_all, ug_all, ud_all = greedy_match(gts, dets, threshold, require_same_class=True)
    tp, fp, fn = len(m_all), len(ud_all), len(ug_all)
    p, r, f1 = prf(tp, fp, fn)
    err_str = f"{sum(x[2] for x in m_all) / tp:.3f}" if tp > 0 else "N/A"
    print("-" * 78)
    print(f"{'OVERALL(cls)':<14} {len(gts):>4} {len(dets):>4} {tp:>4} {fp:>4} {fn:>4} {p*100:>6.1f}% {r*100:>6.1f}% {f1*100:>6.1f}% {err_str:>11}")

    m_loc, ug_loc, ud_loc = greedy_match(gts, dets, threshold, require_same_class=False)
    tp2, fp2, fn2 = len(m_loc), len(ud_loc), len(ug_loc)
    p2, r2, f12 = prf(tp2, fp2, fn2)
    err2 = f"{sum(x[2] for x in m_loc) / tp2:.3f}" if tp2 > 0 else "N/A"
    print(f"{'LOCALIZATION':<14} {len(gts):>4} {len(dets):>4} {tp2:>4} {fp2:>4} {fn2:>4} {p2*100:>6.1f}% {r2*100:>6.1f}% {f12*100:>6.1f}% {err2:>11}")
    print("=" * 78)

    if m_loc:
        print("\nMatched detections (localization):")
        for g, d, err in sorted(m_loc, key=lambda x: x[0]["s_m"]):
            tag = "OK" if g["type"] == d["type"] else f"MISCLS({d['type']})"
            print(
                f"  {g['id']} (s={g['s_m']:5.1f}m, GT={g['type']:<9}) <-> {d['id']} "
                f"(conf={d['confidence']:.2f}, hits={d['hits']:2d}) | err={err:.3f}m | {tag}"
            )
    if ug_loc:
        print("\nMissed ground-truth defects:")
        for g in ug_loc:
            print(f"  {g['id']} s={g['s_m']:5.1f}m type={g['type']:<9} tier={g['size_tier']:<6} pos={g['position_ned']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, default=REPO_ROOT / "config" / "defects_ground_truth.yaml")
    ap.add_argument("--report", type=Path, default=REPO_ROOT / "reports" / "inspection_report.json")
    ap.add_argument("--threshold", type=float, default=0.85)
    args = ap.parse_args()
    evaluate(args.gt, args.report, args.threshold)


if __name__ == "__main__":
    main()
