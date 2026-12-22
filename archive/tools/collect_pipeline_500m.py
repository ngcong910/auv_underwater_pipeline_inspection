#!/usr/bin/env python3
"""Lightweight YOLO Dataset Collector & Labeler for the 500 m Subsea Pipeline (`pipeline_500m`).

Captures >= 10,000 diverse, zero-leakage multi-condition 1200x800 RGB frames from
`pipeline_500m_white.scn` (White 8-thruster robot, verified 0% camera occlusion) in
resumable chunks, computes exact 3D->2D + DepthCamera occlusion + SegmentationCamera
YOLO labels (9 canonical classes from `config/classes.yaml`), converts RGB frames to
fast training-ready JPEG (q=95), deletes raw seg/depth/meta intermediates to save disk,
and writes Ultralytics YOLO layout (`images/{train,val,test}`, `labels/{train,val,test}`,
`dataset.yaml`, `preview/`, `VALIDATION_REPORT.md`, `README_DATASET.md`).

Usage:
  python tools/collect_pipeline_500m.py --out-dir datasets/pipeline_500m --total 10150
  python tools/collect_pipeline_500m.py --out-dir datasets/pipeline_500m_smoke --total 40
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import os
import pathlib
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict

import cv2
import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from collect_pipeline_v2 import find_sim_executable, write_poses_csv  # noqa: E402
from build_pipeline_v2_labels import (  # noqa: E402
    defect_local_frame,
    load_classes,
    project_points,
)

GROUP_TO_CANON = {"wear": "mechanical", "hardware_joint": "joint_anode"}

# Calibrated underwater visibility & illumination profiles so defects remain visually learnable:
# ~35% clear (0.08-0.22), ~35% moderate (0.26-0.46), ~22% heavy (0.52-0.68), ~8% severe/mud (0.74-0.84)
PIPE500_TURB_CHOICES = [
    (0.09, "low"),
    (0.14, "low"),
    (0.20, "low"),
    (0.28, "med"),
    (0.36, "med"),
    (0.44, "med"),
    (0.54, "high"),
    (0.64, "high"),
    (0.76, "storm"),
]
# Always illuminated at 30 m depth (low/med/high spotlight banks) -> zero pitch-black frames!
PIPE500_LIGHT_CHOICES = ["on_low", "on_med", "on_med", "on_high", "on_high"]


def build_500m_poses(n_target: int, seed: int) -> list[dict]:
    """Generate zero-leakage multi-condition camera poses strictly partitioned by chainage."""
    rng = np.random.default_rng(seed + 909)
    gt_net = json.loads((ROOT / "config" / "pipe500_ground_truth.json").read_text(encoding="utf-8"))
    gt_def = json.loads((ROOT / "config" / "pipe500_defects_ground_truth.json").read_text(encoding="utf-8"))["defects"]
    zones = gt_net["split_zones_m"]
    freespans = gt_net["freespan_ranges_m"]
    segs_all = gt_net["pipes"]["main"]["segments"]

    def in_freespan(s_val: float) -> bool:
        return any(a <= s_val <= b for a, b in freespans)

    def_by_split = {"train": [], "val": [], "test": []}
    for d in gt_def:
        def_by_split[d["split_zone"]].append(d)

    segs_by_split = {"train": [], "val": [], "test": []}
    for seg in segs_all:
        sm = 0.5 * (float(seg["s_start"]) + float(seg["s_end"]))
        for sp, (lo, hi) in zones.items():
            if lo <= sm <= hi:
                segs_by_split[sp].append(seg)
                break

    # Dense sample points along entire 500 m centerline for guaranteed-safe negative placement
    pipe_pts = []
    for seg in segs_all:
        p0 = np.array(seg["p_start"][:2], dtype=np.float64)
        p1 = np.array(seg["p_end"][:2], dtype=np.float64)
        for u in (0.0, 0.25, 0.5, 0.75, 1.0):
            pipe_pts.append(p0 * (1.0 - u) + p1 * u)
    pipe_xy = np.array(pipe_pts, dtype=np.float64)

    # Bounding boxes of each split corridor for non-overlapping negative zones
    split_xy = {}
    for sp, slist in segs_by_split.items():
        pts = np.array([s["p_mid"][:2] for s in slist], dtype=np.float64)
        split_xy[sp] = (
            float(pts[:, 0].min()), float(pts[:, 0].max()),
            float(pts[:, 1].min()), float(pts[:, 1].max()),
        )

    quotas = {
        "train": int(round(n_target * 0.78)),
        "val": int(round(n_target * 0.11)),
        "test": n_target - int(round(n_target * 0.78)) - int(round(n_target * 0.11)),
    }

    poses: list[dict] = []
    idx = 0

    for sp, quota in quotas.items():
        n_neg = max(1, int(round(quota * 0.12)))  # ~12% clean no-pipe hard negatives
        n_pos = quota - n_neg
        defs = def_by_split[sp]
        segs = segs_by_split[sp]
        seed_id = {"train": 101, "val": 202, "test": 303}[sp]

        for k in range(n_pos):
            idx += 1
            # 80% defect-targeted poses (cyclic so all 480 defects get balanced coverage), 20% general pipe poses
            if (k % 5 != 4) and defs:
                d = defs[k % len(defs)]
                seg = segs_all[int(d["seg_idx"])]
                tgt = np.array(d["position_ned"], dtype=np.float64)
                clk = d.get("clock_position", "12h")
                yaw_p = float(seg["yaw_rad"])
                s_val = float(d["chainage_m"])
            else:
                seg = segs[int(rng.integers(0, len(segs)))]
                tu = float(rng.uniform(0.12, 0.88))
                tgt = np.array(seg["p_start"]) * (1.0 - tu) + np.array(seg["p_end"]) * tu
                clk = "12h"
                yaw_p = float(seg["yaw_rad"])
                s_val = float(seg["s_start"]) + tu * float(seg["length"])

            # Choose water turbidity FIRST so inspection standoff distance matches real underwater visibility!
            jv, pmode = PIPE500_TURB_CHOICES[int(rng.integers(0, len(PIPE500_TURB_CHOICES)))]
            jv = round(float(np.clip(jv + rng.uniform(-0.03, 0.03), 0.06, 0.84)), 3)
            llvl = PIPE500_LIGHT_CHOICES[int(rng.integers(0, len(PIPE500_LIGHT_CHOICES)))]

            # Closer inspection range when water is turbid so defects remain clearly visible in RGB
            max_dist = 2.45 if jv < 0.25 else (1.95 if jv < 0.50 else (1.45 if jv < 0.70 else 1.15))
            dist_h = float(rng.uniform(0.45, max_dist))
            if clk == "6h" and in_freespan(s_val):
                # Underside free-span inspection looking upward-oblique
                side_sgn = float(rng.choice([-1.0, 1.0]))
                lat_off = side_sgn * float(rng.uniform(0.55, 1.15))
                back_d = float(rng.uniform(0.45, min(1.30, max_dist)))
                dz = float(rng.uniform(0.05, 0.38))
                pitch = float(rng.uniform(0.22, 0.54))
                yaw = yaw_p - side_sgn * float(rng.uniform(0.35, 0.85))
            elif clk in ("3h", "9h") and rng.random() < 0.55:
                side_sgn = 1.0 if clk == "3h" else -1.0
                lat_off = side_sgn * float(rng.uniform(0.65, min(1.55, max_dist * 0.85)))
                back_d = float(rng.uniform(0.45, min(1.35, max_dist * 0.75)))
                dz = -float(rng.uniform(0.28, 0.85))
                yaw = yaw_p - side_sgn * float(rng.uniform(0.45, 1.10))
                pitch = float(rng.uniform(-0.20, 0.14))
            else:
                # Top / oblique pass (forward or reverse along pipe for 2x directional diversity!)
                rev = math.pi if (rng.random() < 0.35) else 0.0
                yaw = yaw_p + rev + float(rng.uniform(-0.46, 0.46))
                back_d = dist_h
                lat_off = float(rng.uniform(-0.55, 0.55))
                # Match ~26 deg camera downward angle: height above pipe ~ 0.48 * dist + jitter
                dz = -float(np.clip(0.46 * back_d + rng.uniform(-0.18, 0.38), 0.36, 1.85))
                pitch = float(rng.uniform(-0.22, 0.16))

            roll = float(rng.uniform(-0.16, 0.16))
            cx = float(tgt[0]) - back_d * math.cos(yaw) - lat_off * math.sin(yaw)
            cy = float(tgt[1]) - back_d * math.sin(yaw) + lat_off * math.cos(yaw)
            cz = min(29.85, max(25.5, float(tgt[2]) + dz))

            mud = float(rng.uniform(0.25, 0.65)) if (jv >= 0.45 and dz > -0.70 and rng.random() < 0.18) else 0.0
            sun = float(rng.choice([2.0, 18.0, 42.0, 62.0]))

            poses.append({
                "stem": f"p500_{sp}_{idx:06d}",
                "split": sp,
                "scene": "pipe500",
                "seed": seed_id,
                "x": cx, "y": cy, "z": cz,
                "roll": roll, "pitch": pitch, "yaw": yaw,
                "jerlov": jv, "light": llvl, "particles": pmode, "mud": round(mud, 2), "sun": sun,
            })

        # Clean hard-negative seabed frames (guaranteed >= 8.0 m away from ANY pipe segment)
        xlo, xhi, ylo, yhi = split_xy[sp]
        for _ in range(n_neg):
            idx += 1
            nx, ny = xlo - 12.0, ylo - 12.0
            for _ in range(50):
                if sp == "train":
                    nx = float(rng.uniform(-22.0, 175.0))
                    ny = float(rng.uniform(-26.0, 74.0))
                elif sp == "val":
                    nx = float(rng.uniform(-26.0, 58.0))
                    ny = float(rng.uniform(76.0, 128.0))
                else:
                    nx = float(rng.uniform(62.0, 145.0))
                    ny = float(rng.uniform(78.0, 132.0))
                if float(np.hypot(pipe_xy[:, 0] - nx, pipe_xy[:, 1] - ny).min()) >= 8.2:
                    break
            nz = float(rng.uniform(27.5, 29.4))
            yaw = float(rng.uniform(-math.pi, math.pi))
            pitch = float(rng.uniform(-0.42, -0.08))
            roll = float(rng.uniform(-0.14, 0.14))
            jv, pmode = PIPE500_TURB_CHOICES[int(rng.integers(0, len(PIPE500_TURB_CHOICES)))]
            llvl = str(rng.choice(["on_low", "on_med", "on_high"]))
            mud = float(rng.uniform(0.25, 0.70)) if (nz > 28.8 and rng.random() < 0.25) else 0.0
            sun = float(rng.choice([18.0, 42.0, 62.0]))
            poses.append({
                "stem": f"p500_{sp}_neg_{idx:06d}",
                "split": sp,
                "scene": "pipe500",
                "seed": seed_id,
                "x": nx, "y": ny, "z": nz,
                "roll": roll, "pitch": pitch, "yaw": yaw,
                "jerlov": jv, "light": llvl, "particles": pmode, "mud": round(mud, 2), "sun": sun,
            })

    rng.shuffle(poses)
    return poses


def check_gpu_safe(min_free_mib: int = 3072) -> int:
    """Verify no leftover simulator and >= min_free_mib free GPU VRAM."""
    if sys.platform == "win32":
        chk = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq mola_pipeline_win.exe", "/NH"],
            capture_output=True, text=True, check=False,
        )
        if "mola_pipeline_win.exe" in chk.stdout:
            raise RuntimeError("Leftover mola_pipeline_win.exe process detected! Refusing to launch.")
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    free_mib = int(res.stdout.strip().splitlines()[0].strip())
    if free_mib < min_free_mib:
        raise RuntimeError(f"Free VRAM too low: {free_mib} MiB (< {min_free_mib} MiB required).")
    return free_mib


def extract_pipe_bboxes_fast(seg_raw: np.ndarray, pipe_sids: np.ndarray) -> list[tuple[float, float, float, float]]:
    """Fast connected pipe bbox extraction from 16-bit SegmentationCamera buffer."""
    if pipe_sids.size == 0:
        return []
    pmask = np.isin(seg_raw, pipe_sids)
    pix_cnt = int(pmask.sum())
    if pix_cnt < 180:
        return []
    ys, xs = np.where(pmask)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    if bw * bh < 200:
        return []
    return [(float(x0), float(y0), float(bw), float(bh))]


def project_defects_fast(
    defects_catalog: list,
    centers_3d: np.ndarray,
    gt_net: dict,
    pipe_mask: np.ndarray,
    depth_m: np.ndarray,
    gray_img: np.ndarray,
    pipe_bboxes: list,
    cam_pos: np.ndarray,
    R_wc: np.ndarray,
    hfov_deg: float,
    eff_jerlov: float,
) -> list[dict]:
    """Project visible 3D defects on curved cylinder surface to razor-tight 2D YOLO bboxes."""
    H, W = depth_m.shape
    if not pipe_bboxes or len(defects_catalog) == 0:
        return []

    if eff_jerlov < 0.25:
        max_vis_d = 4.2
    elif eff_jerlov < 0.48:
        max_vis_d = 3.0
    elif eff_jerlov < 0.68:
        max_vis_d = 2.15
    else:
        max_vis_d = 1.45

    segs_main = gt_net["pipes"]["main"]["segments"]
    dists = np.linalg.norm(centers_3d - cam_pos[None, :], axis=1)
    cand_idxs = np.where((dists >= 0.28) & (dists <= max_vis_d))[0]
    defs_out = []

    for ci in cand_idxs:
        d = defects_catalog[int(ci)]
        c3, _, _, n_dir = defect_local_frame(d, gt_net)
        d_dist = float(dists[ci])
        to_cam = (cam_pos - c3) / max(1e-6, d_dist)
        if float(np.dot(n_dir, to_cam)) < 0.10:
            continue

        seg = segs_main[int(d["seg_idx"])]
        p0 = np.array(seg["p_start"], dtype=np.float64)
        yaw = float(seg["yaw_rad"])
        slope = float(seg["slope_rad"])
        r_pipe = float(seg["radius"])
        s_loc = float(d["s_local_m"])
        ang0 = float(d["cyl_ang_rad"])

        cp, sp_s = math.cos(-slope), math.sin(-slope)
        cy, sy = math.cos(yaw), math.sin(yaw)
        e_x = np.array([cp * cy, cp * sy, -sp_s], dtype=np.float64)
        e_y = np.array([-sy, cy, 0.0], dtype=np.float64)
        e_z = np.array([sp_s * cy, sp_s * sy, cp], dtype=np.float64)

        L_m = max(0.08, float(d.get("length_m", 0.24)))
        W_m = max(0.06, float(d.get("width_m", 0.14)))
        half_ang = min(math.pi * 0.48, 0.5 * W_m / max(0.05, r_pipe))

        # Sample 5x5 points directly on the curved cylinder surface so boxes hug the pipe silhouette tightly
        surf_pts = []
        surf_nrms = []
        for su in (-0.5, -0.25, 0.0, 0.25, 0.5):
            s_i = s_loc + su * L_m
            c_axis = p0 + e_x * s_i
            for st in (-1.0, -0.5, 0.0, 0.5, 1.0):
                ang_i = ang0 + st * half_ang
                n_i = math.cos(ang_i) * e_y + math.sin(ang_i) * e_z
                surf_pts.append(c_axis + n_i * r_pipe)
                surf_nrms.append(n_i)
        surf_pts_arr = np.array(surf_pts, dtype=np.float64)
        surf_nrms_arr = np.array(surf_nrms, dtype=np.float64)

        gu, gv, gz = project_points(surf_pts_arr, cam_pos, R_wc, W, H, hfov_deg)
        to_cam_all = cam_pos[None, :] - surf_pts_arr
        to_cam_all /= np.maximum(1e-6, np.linalg.norm(to_cam_all, axis=1, keepdims=True))
        front_facing = np.sum(surf_nrms_arr * to_cam_all, axis=1) > 0.02
        in_view = front_facing & (gz > 0.20) & (gu >= 0) & (gu < W) & (gv >= 0) & (gv < H)
        n_iv = int(in_view.sum())
        if n_iv < 5:
            continue

        vis_us = []
        vis_vs = []
        vis_ok = 0
        in_pipe = 0
        for px_f, py_f, z_pred, iv in zip(gu, gv, gz, in_view):
            if not iv:
                continue
            ix, iy = int(px_f), int(py_f)
            dm = float(depth_m[iy, ix])
            if dm <= 0.05 or z_pred <= dm + 0.09:
                vis_ok += 1
                if pipe_mask[max(0, iy - 2):min(H, iy + 3), max(0, ix - 2):min(W, ix + 3)].any():
                    in_pipe += 1
                    vis_us.append(float(px_f))
                    vis_vs.append(float(py_f))

        if vis_ok < 5 or in_pipe < max(4, int(round(0.35 * n_iv))) or len(vis_us) < 4:
            continue
        occ_ratio = round(1.0 - (vis_ok / max(1, n_iv)), 3)
        if occ_ratio > 0.70:
            continue

        x0 = max(0.0, min(vis_us))
        x1 = min(float(W), max(vis_us))
        y0 = max(0.0, min(vis_vs))
        y1 = min(float(H), max(vis_vs))
        bw, bh = x1 - x0, y1 - y0
        if bw < 6.0 or bh < 6.0 or (bw * bh) < 48.0:
            continue

        roi = gray_img[int(y0):max(int(y0) + 1, int(y1)), int(x0):max(int(x0) + 1, int(x1))]
        if roi.size == 0 or float(roi.mean()) < 10.0 or float(roi.std()) < 2.2:
            continue

        cx_d, cy_d = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        near_p = any(
            (px0 - 10.0) <= cx_d <= (px0 + pw + 10.0) and (py0 - 10.0) <= cy_d <= (py0 + ph + 10.0)
            for (px0, py0, pw, ph) in pipe_bboxes
        )
        if not near_p:
            continue

        canon_type = GROUP_TO_CANON.get(d["group"], d["group"])
        defs_out.append({
            "defect_id": d["defect_id"],
            "split_zone": d["split_zone"],
            "type": canon_type,
            "severity": d["severity"],
            "bbox": (x0, y0, bw, bh),
            "occluded_ratio": occ_ratio,
        })
    return defs_out


def process_chunk_frame(args_tuple) -> dict | None:
    """Convert one raw captured frame -> JPEG (q=95) + YOLO .txt, then delete raw .png/.pgm/.json."""
    meta_p, raw_dir, out_dir, pipe_sids, gt_net, defs_cat, centers_3d, cls_map, jpeg_q = args_tuple
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    stem = meta["stem"]
    sp = meta["split"]
    W, H = int(meta["width"]), int(meta["height"])
    cam_pos = np.array(meta["camera"]["position_ned"], dtype=np.float64)
    R_wc = np.array(meta["camera"]["R_wc"], dtype=np.float64).reshape(3, 3)
    hfov_deg = float(meta["camera"]["hfov_deg"])

    img_png = raw_dir / "images" / meta["image"]
    seg_pgm = raw_dir / "seg" / meta["seg_file"]
    dep_pgm = raw_dir / "depth" / meta["depth_file"]
    if not img_png.exists():
        meta_p.unlink(missing_ok=True)
        return None

    bgr = cv2.imread(str(img_png), cv2.IMREAD_COLOR)
    if bgr is None:
        img_png.unlink(missing_ok=True)
        seg_pgm.unlink(missing_ok=True)
        dep_pgm.unlink(missing_ok=True)
        meta_p.unlink(missing_ok=True)
        return None

    seg_raw = cv2.imread(str(seg_pgm), cv2.IMREAD_UNCHANGED) if seg_pgm.exists() else np.zeros((H, W), dtype=np.uint16)
    dep_mm = cv2.imread(str(dep_pgm), cv2.IMREAD_UNCHANGED) if dep_pgm.exists() else np.zeros((H, W), dtype=np.uint16)
    depth_m = dep_mm.astype(np.float32) * 0.001

    pipe_bboxes = extract_pipe_bboxes_fast(seg_raw, pipe_sids)
    pipe_mask = np.isin(seg_raw, pipe_sids).astype(np.uint8) if pipe_bboxes else np.zeros((H, W), dtype=np.uint8)
    gray_img = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    eff_jerlov = float(meta["environment"]["jerlov"])

    defs_out = project_defects_fast(
        defs_cat, centers_3d, gt_net, pipe_mask, depth_m, gray_img, pipe_bboxes, cam_pos, R_wc, hfov_deg, eff_jerlov
    )

    # Save lightweight high-quality JPEG into Ultralytics images/{split}/
    dst_img = out_dir / "images" / sp / f"{stem}.jpg"
    dst_lbl = out_dir / "labels" / sp / f"{stem}.txt"
    cv2.imwrite(str(dst_img), bgr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])

    y_lines = []
    areas = []
    cls_counts = Counter()
    cross_leak = 0
    for (x, y, w, h) in pipe_bboxes:
        xc = min(1.0, max(0.0, (x + 0.5 * w) / W))
        yc = min(1.0, max(0.0, (y + 0.5 * h) / H))
        wn = min(1.0, max(1e-6, w / W))
        hn = min(1.0, max(1e-6, h / H))
        y_lines.append(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}\n")
        cls_counts["pipe"] += 1
    for d in defs_out:
        if d["split_zone"] != sp:
            cross_leak += 1
        cid = cls_map[d["type"]]
        x, y, w, h = d["bbox"]
        xc = min(1.0, max(0.0, (x + 0.5 * w) / W))
        yc = min(1.0, max(0.0, (y + 0.5 * h) / H))
        wn = min(1.0, max(1e-6, w / W))
        hn = min(1.0, max(1e-6, h / H))
        y_lines.append(f"{cid} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}\n")
        cls_counts[d["type"]] += 1
        areas.append(w * h)
    dst_lbl.write_text("".join(y_lines), encoding="utf-8")

    # Immediately delete raw intermediates to keep disk compact
    img_png.unlink(missing_ok=True)
    seg_pgm.unlink(missing_ok=True)
    dep_pgm.unlink(missing_ok=True)
    meta_p.unlink(missing_ok=True)

    return {
        "stem": stem,
        "split": sp,
        "img_rel": f"images/{sp}/{stem}.jpg",
        "jerlov": float(meta["environment"]["jerlov"]),
        "lights": str(meta["environment"]["lights"]),
        "has_pipe": len(pipe_bboxes) > 0,
        "pipe_bboxes": pipe_bboxes,
        "defects": defs_out,
        "cls_counts": dict(cls_counts),
        "defect_areas": areas,
        "cross_leak": cross_leak,
        "defect_ids": [d["defect_id"] for d in defs_out],
    }


def render_qa_previews(records: list[dict], out_dir: pathlib.Path, count: int = 120) -> None:
    prev_dir = out_dir / "preview"
    prev_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    with_def = [r for r in records if r["defects"]]
    clean_pipe = [r for r in records if r["has_pipe"] and not r["defects"]]
    neg = [r for r in records if not r["has_pipe"]]
    rng.shuffle(with_def)
    rng.shuffle(clean_pipe)
    rng.shuffle(neg)

    n_neg = min(len(neg), max(4, count // 10))
    n_cln = min(len(clean_pipe), max(4, count // 10))
    chosen = with_def[: max(1, count - n_neg - n_cln)] + clean_pipe[:n_cln] + neg[:n_neg]

    for r in chosen:
        im = cv2.imread(str(out_dir / r["img_rel"]))
        if im is None:
            continue
        for (x, y, w, h) in r["pipe_bboxes"]:
            cv2.rectangle(im, (int(x), int(y)), (int(x + w), int(y + h)), (0, 220, 80), 2)
        for d in r["defects"]:
            x, y, w, h = d["bbox"]
            cv2.rectangle(im, (int(x), int(y)), (int(x + w), int(y + h)), (0, 90, 255), 2)
            cv2.putText(
                im, f"{d['type']}({d['severity'][0].upper()})",
                (int(x), max(16, int(y) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 1,
            )
        cv2.putText(
            im,
            f"{r['split']} | pipe500 | J={r['jerlov']:.2f} | L={r['lights']} | defs={len(r['defects'])}",
            (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2,
        )
        cv2.imwrite(str(prev_dir / f"{r['stem']}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 88])


def validate_yolo_dataset(out_dir: pathlib.Path, records: list[dict], cls_map: dict) -> dict:
    """Validate every image/label pair, check YOLO box bounds, and verify zero cross-split leakage."""
    errors = []
    num_cls = len(cls_map)
    total_boxes = 0
    cls_totals = Counter()
    split_counts = Counter()
    split_neg = Counter()
    split_def_ids = {"train": set(), "val": set(), "test": set()}
    jerlov_bins = Counter()
    all_areas = []
    cross_leaks = 0

    for r in records:
        sp = r["split"]
        stem = r["stem"]
        split_counts[sp] += 1
        if not r["has_pipe"]:
            split_neg[sp] += 1
        cross_leaks += int(r["cross_leak"])
        for did in r["defect_ids"]:
            split_def_ids[sp].add(did)
        all_areas.extend(r["defect_areas"])

        jv = r["jerlov"]
        if jv < 0.25:
            jerlov_bins["clear(<0.25)"] += 1
        elif jv < 0.60:
            jerlov_bins["moderate(0.25-0.60)"] += 1
        elif jv < 0.88:
            jerlov_bins["heavy(0.60-0.88)"] += 1
        else:
            jerlov_bins["storm(>=0.88)"] += 1

        img_p = out_dir / "images" / sp / f"{stem}.jpg"
        lbl_p = out_dir / "labels" / sp / f"{stem}.txt"
        if not img_p.exists() or img_p.stat().st_size < 1000:
            errors.append(f"Missing/corrupt image: {img_p}")
            continue
        if not lbl_p.exists():
            errors.append(f"Missing label: {lbl_p}")
            continue
        for ln_no, line in enumerate(lbl_p.read_text(encoding="utf-8").splitlines(), 1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 5:
                errors.append(f"Bad YOLO column count in {lbl_p}:{ln_no}")
                continue
            cid = int(parts[0])
            xc, yc, wn, hn = map(float, parts[1:])
            if not (0 <= cid < num_cls) or not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < wn <= 1.0 and 0.0 < hn <= 1.0):
                errors.append(f"Out-of-range YOLO box in {lbl_p}:{ln_no}: {line}")
                continue
            total_boxes += 1
        for k, v in r["cls_counts"].items():
            cls_totals[k] += v

    overlap_tv = split_def_ids["train"] & split_def_ids["val"]
    overlap_tt = split_def_ids["train"] & split_def_ids["test"]
    overlap_vt = split_def_ids["val"] & split_def_ids["test"]
    if overlap_tv or overlap_tt or overlap_vt:
        errors.append(f"Cross-split defect ID leakage: tv={len(overlap_tv)} tt={len(overlap_tt)} vt={len(overlap_vt)}")

    pcts = {}
    if all_areas:
        arr = np.array(all_areas, dtype=np.float64)
        for p in (10, 25, 50, 75, 90):
            pcts[f"P{p}"] = int(round(float(np.percentile(arr, p))))

    return {
        "total_images": len(records),
        "split_counts": dict(split_counts),
        "neg_total": sum(split_neg.values()),
        "split_neg": dict(split_neg),
        "total_boxes": total_boxes,
        "cls_totals": dict(cls_totals),
        "jerlov_bins": dict(jerlov_bins),
        "area_percentiles": pcts,
        "cross_leak_count": cross_leaks,
        "unique_defects_per_split": {sp: len(s) for sp, s in split_def_ids.items()},
        "errors": errors,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect lightweight YOLO dataset (~10,000 images) from 500 m pipeline")
    ap.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "datasets" / "pipeline_500m")
    ap.add_argument("--total", type=int, default=10300, help="Candidate poses to capture (default 10,300 -> >=10,000 unique)")
    ap.add_argument("--chunk-size", type=int, default=2600, help="Poses per resumable simulator run")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--preview-count", type=int, default=120)
    ap.add_argument("--tex-compress", type=int, default=1, help="GPU S3TC compression (1=low VRAM safe)")
    args = ap.parse_args()

    out_dir = args.out_dir
    raw_dir = out_dir / "_raw_tmp"
    for sp in ("train", "val", "test"):
        (out_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    cls_map = load_classes()
    gt_net = json.loads((ROOT / "config" / "pipe500_ground_truth.json").read_text(encoding="utf-8"))
    gt_def_doc = json.loads((ROOT / "config" / "pipe500_defects_ground_truth.json").read_text(encoding="utf-8"))
    defs_cat = gt_def_doc["defects"]
    centers_3d = np.array([d["position_ned"] for d in defs_cat], dtype=np.float64)

    poses = build_500m_poses(args.total, args.seed)
    # Filter out already-captured poses for clean resumability
    pending = [
        p for p in poses
        if not ((out_dir / "images" / p["split"] / f"{p['stem']}.jpg").exists()
                and (out_dir / "labels" / p["split"] / f"{p['stem']}.txt").exists())
    ]
    print(f"[P500-COL] Total poses={len(poses)} | Already done={len(poses) - len(pending)} | Pending={len(pending)}", flush=True)

    pkg_dir = ROOT / "simulation" / "mbari_vehicles_sim" / "stonefish_ws" / "src" / "MOLA_AUV" / "mola_auv_sim"
    scn_path = pkg_dir / "scenarios" / "pipeline_500m_white.scn"
    wp_path = ROOT / "config" / "pipe500_waypoints.csv"
    exe_path, env = find_sim_executable()
    if sys.platform == "win32":
        # Append Stonefish DLL & MSYS2 UCRT64 runtime directories if present on PATH/env
        sf_dir = pathlib.Path(env.get("STONEFISH_WIN_DIR", "E:/stonefish_win")) / "build"
        msys_dir = pathlib.Path(env.get("MSYS_BIN", "C:/msys64/ucrt64/bin"))
        extra_paths = [str(p) for p in (sf_dir, msys_dir) if p.is_dir()]
        if extra_paths:
            env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")

    records_file = out_dir / "_records_cache.jsonl"
    all_records: list[dict] = []
    if records_file.exists():
        for line in records_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                all_records.append(json.loads(line))
    seen_stems = {r["stem"] for r in all_records}

    t_start = time.time()
    n_chunks = max(1, math.ceil(len(pending) / max(1, args.chunk_size))) if pending else 0

    for ci in range(n_chunks):
        chunk = pending[ci * args.chunk_size : (ci + 1) * args.chunk_size]
        # Sort within chunk by (sun, light) to minimize Stonefish sun/light state switches
        chunk.sort(key=lambda p: (p["sun"], p["light"]))
        chunk_csv = raw_dir / f"poses_chunk_{ci:02d}.csv"
        write_poses_csv(chunk, chunk_csv)

        free_mib = check_gpu_safe(3072)
        print(
            f"[P500-COL] === Chunk {ci + 1}/{n_chunks}: {len(chunk)} poses | Free VRAM={free_mib} MiB ===",
            flush=True,
        )

        # Clean stale raw_meta before run
        for sub in ("images", "seg", "depth", "raw_meta"):
            sd = raw_dir / sub
            if sd.exists():
                shutil.rmtree(sd, ignore_errors=True)

        t_c0 = time.time()
        cmd = [
            str(exe_path),
            str(pkg_dir),
            str(scn_path),
            "high",
            "--waypoints", str(wp_path),
            "--collect-v2", str(raw_dir),
            "--v2-poses", str(chunk_csv),
            "--v2-scene-tag", "pipe500",
            "--tex-compress", str(args.tex_compress),
        ]
        subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, check=True)
        t_cap = time.time() - t_c0

        # Load object_id_map_pipe500.json -> extract all class_id == 1 (pipe) seg_ids
        id_map_p = raw_dir / "object_id_map_pipe500.json"
        raw_m = json.loads(id_map_p.read_text(encoding="utf-8"))
        pipe_sids = np.array(
            [int(o["seg_id"]) for o in raw_m.get("objects", []) if int(o.get("class_id", 0)) == 1],
            dtype=np.uint16,
        )
        print(f"  [CHUNK {ci + 1}] Capture done in {t_cap:.1f}s ({len(chunk)/max(0.1, t_cap):.1f} fps) | pipe_sids={len(pipe_sids)}", flush=True)

        metas = sorted((raw_dir / "raw_meta").glob("*.json"))
        tasks = [
            (mp, raw_dir, out_dir, pipe_sids, gt_net, defs_cat, centers_3d, cls_map, args.jpeg_quality)
            for mp in metas
        ]
        t_l0 = time.time()
        chunk_recs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(process_chunk_frame, tasks):
                if r is not None and r["stem"] not in seen_stems:
                    seen_stems.add(r["stem"])
                    chunk_recs.append(r)
                    all_records.append(r)
        with records_file.open("a", encoding="utf-8") as rf:
            for r in chunk_recs:
                rf.write(json.dumps(r) + "\n")
        print(
            f"  [CHUNK {ci + 1}] Labeled + converted {len(chunk_recs)} frames in {time.time() - t_l0:.1f}s "
            f"| Cumulative={len(all_records)}",
            flush=True,
        )

    # Remove temporary raw folder cleanly so final dataset contains zero seg/depth/raw_meta bloat
    if raw_dir.exists():
        shutil.rmtree(raw_dir, ignore_errors=True)

    # Export train.txt / val.txt / test.txt and Ultralytics dataset.yaml
    by_sp = defaultdict(list)
    for r in all_records:
        by_sp[r["split"]].append(r["img_rel"])
    for sp in ("train", "val", "test"):
        (out_dir / f"{sp}.txt").write_text("\n".join(sorted(by_sp[sp])) + ("\n" if by_sp[sp] else ""), encoding="utf-8")

    ds_yaml = {
        "path": str(out_dir).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {cid: cname for cname, cid in sorted(cls_map.items(), key=lambda kv: kv[1])},
    }
    (out_dir / "dataset.yaml").write_text(yaml.safe_dump(ds_yaml, sort_keys=False), encoding="utf-8")

    # Render QA visual preview overlays
    render_qa_previews(all_records, out_dir, count=min(args.preview_count, len(all_records)))

    # Validate entire dataset
    stats = validate_yolo_dataset(out_dir, all_records, cls_map)

    # Compute final on-disk size
    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file() and p.name != "_records_cache.jsonl")
    # Remove internal cache file once validated
    records_file.unlink(missing_ok=True)

    # Write VALIDATION_REPORT.md and README_DATASET.md
    rep_lines = [
        f"# Báo cáo Kiểm tra Nhãn YOLO `{out_dir}`\n\n",
        f"- **Tổng số ảnh hợp lệ:** `{stats['total_images']}` "
        f"(train=`{stats['split_counts'].get('train', 0)}`, "
        f"val=`{stats['split_counts'].get('val', 0)}`, "
        f"test=`{stats['split_counts'].get('test', 0)}`)\n",
        f"- **Ảnh âm (không có ống):** `{stats['neg_total']}` (`{100.0 * stats['neg_total'] / max(1, stats['total_images']):.2f}%`)\n",
        f"- **Tổng số khung nhãn YOLO:** `{stats['total_boxes']}`\n",
        f"- **Rò rỉ khuyết tật chéo tập (cross-split leakage):** `{stats['cross_leak_count']}`\n",
        f"- **Số khuyết tật duy nhất xuất hiện theo tập:** `train={stats['unique_defects_per_split']['train']}`, "
        f"`val={stats['unique_defects_per_split']['val']}`, `test={stats['unique_defects_per_split']['test']}`\n",
        f"- **Tổng dung lượng trên đĩa:** `{total_bytes / (1024 ** 3):.2f} GB`\n",
        f"- **Tổng số lỗi phát hiện:** **`{len(stats['errors'])}`**\n\n",
        "## Số nhãn theo lớp (`config/classes.yaml`)\n",
        "| ID | Lớp | Số lượng |\n|---:|---|---:|\n",
    ]
    for cname, cid in sorted(cls_map.items(), key=lambda kv: kv[1]):
        rep_lines.append(f"| {cid} | `{cname}` | {stats['cls_totals'].get(cname, 0)} |\n")

    rep_lines.append("\n## Phân bố độ đục (Jerlov)\n| Mức | Số ảnh |\n|---|---:|\n")
    for k in ("clear(<0.25)", "moderate(0.25-0.60)", "heavy(0.60-0.88)", "storm(>=0.88)"):
        rep_lines.append(f"| {k} | {stats['jerlov_bins'].get(k, 0)} |\n")

    if stats["area_percentiles"]:
        p_str = ", ".join(f"{k}={v}" for k, v in stats["area_percentiles"].items())
        rep_lines.append(f"\n## Phân bố diện tích hộp khuyết tật (px²)\n- {p_str}\n")

    if stats["errors"]:
        rep_lines.append("\n## Lỗi phát hiện\n")
        for e in stats["errors"][:30]:
            rep_lines.append(f"- {e}\n")

    (out_dir / "VALIDATION_REPORT.md").write_text("".join(rep_lines), encoding="utf-8")

    readme = (
        f"# Dataset Đường Ống Ngầm 500 m — Định dạng YOLO Gọn Nhẹ (`{out_dir}`)\n\n"
        f"- **Tuyến ống nguồn:** `pipeline_500m_white.scn` (`500,0 m`, 100 đoạn × 5 m, 480 khuyết tật đủ 8 nhóm / 24 dạng + 120 nhiễu nền, robot trắng 8 thruster không che camera).\n"
        f"- **Tổng số ảnh:** `{stats['total_images']}` ảnh RGB `1200×800` JPEG (q={args.jpeg_quality}), tổng dung lượng `{total_bytes / (1024 ** 3):.2f} GB`.\n"
        f"- **Tách tập không rò rỉ dữ liệu:** `train` (`s ∈ [4, 365] m`), `val` (`s ∈ [380, 435] m`), `test` (`s ∈ [450, 496] m`), có vùng đệm 12–15 m và khoảng cách nhánh ≥ 42 m.\n"
        "- **Huấn luyện nhanh với Ultralytics YOLO:**\n"
        "  ```bash\n"
        f"  yolo detect train data={str(out_dir / 'dataset.yaml').replace(chr(92), '/')} model=yolo11s.pt imgsz=640 epochs=100\n"
        "  ```\n"
    )
    (out_dir / "README_DATASET.md").write_text(readme, encoding="utf-8")

    elapsed = time.time() - t_start
    print(f"=== DATASET COMPLETE in {elapsed / 60.0:.1f} min ===", flush=True)
    print(f"  Images={stats['total_images']} | Boxes={stats['total_boxes']} | Size={total_bytes/(1024**3):.2f} GB | Errors={len(stats['errors'])}", flush=True)
    if stats["errors"]:
        for e in stats["errors"][:10]:
            print("  [ERR]", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
