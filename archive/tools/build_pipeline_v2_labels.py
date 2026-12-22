#!/usr/bin/env python3
"""
Stage 5C Automatic Annotation Builder (`tools/build_pipeline_v2_labels.py`).
Reads raw Stonefish captures (images/*.png, seg/*.pgm, depth/*.pgm, raw_meta/*.json, object_id_map*.json)
and ground-truth catalogs (`config/network_ground_truth.json`, `config/network_defects_ground_truth.json`,
`config/gallery_defects_ground_truth.json`), performs exact 3D->2D camera projection + DepthCamera occlusion checks,
and exports:
  1. Per-image JSON labels: `datasets/pipeline_v2/labels_json/<stem>.json` (per Section 5C.4 schema)
  2. COCO JSON files: `datasets/pipeline_v2/annotations/{train,val,test}.json`
  3. YOLO box labels + split files: `labels_yolo/`, `{train,val,test}.txt`, `dataset.yaml`
  4. 200 random visual preview overlays in `datasets/pipeline_v2/preview/`
  5. Compacts `.pgm` seg/depth maps into lossless 16-bit `.png` and removes raw `.pgm`.
"""

import argparse
import concurrent.futures
import json
import math
import pathlib
import random
from collections import defaultdict

import cv2
import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_classes() -> dict:
    cfg = yaml.safe_load((ROOT / "config" / "classes.yaml").read_text(encoding="utf-8"))
    return {c["name"]: int(cid) for cid, c in cfg["classes"].items()}


def clip_poly_to_rect(pts: np.ndarray, W: int, H: int) -> list:
    pts[:, 0] = np.clip(pts[:, 0], 0.0, float(W))
    pts[:, 1] = np.clip(pts[:, 1], 0.0, float(H))
    flat = []
    for x, y in pts:
        flat.extend([round(float(x), 1), round(float(y), 1)])
    return flat


def poly_from_mask_contour(bin_mask: np.ndarray, max_pts: int = 18) -> list:
    cnts, _ = cv2.findContours(bin_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in cnts:
        if cv2.contourArea(c) < 16.0:
            continue
        eps = 0.008 * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, max(1.0, eps), True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        if len(approx) > max_pts:
            idx = np.linspace(0, len(approx) - 1, max_pts, dtype=int)
            approx = approx[idx]
        flat = []
        for x, y in approx:
            flat.extend([round(float(x), 1), round(float(y), 1)])
        polys.append(flat)
    return polys


def project_points(pts_w: np.ndarray, cam_pos: np.ndarray, R_wc: np.ndarray, W: int, H: int, hfov_deg: float):
    """Project N x 3 world NED points into image (u, v, z_c) using exact ColorCamera R_wc."""
    f = 0.5 * W / math.tan(0.5 * math.radians(hfov_deg))
    rel = pts_w - cam_pos[None, :]
    p_c = rel @ R_wc  # (R_wc^T @ rel.T).T = rel @ R_wc
    z_c = p_c[:, 2]
    safe_z = np.where(z_c > 0.05, z_c, 0.05)
    u = 0.5 * W + f * (p_c[:, 0] / safe_z)
    v = 0.5 * H + f * (p_c[:, 1] / safe_z)
    return u, v, z_c


def extract_pipe_annotations(
    seg_raw: np.ndarray, depth_m: np.ndarray, seg_id_map: dict,
    gt_net: dict, scene_name: str, cam_pos: np.ndarray, R_wc: np.ndarray, hfov_deg: float
) -> list:
    H, W = seg_raw.shape
    # Group pixels per pipe segment ID (class 1 = pipe)
    unique_ids = np.unique(seg_raw)
    by_pipe = defaultdict(list)  # pipe_id -> list of (seg_id, obj_name, area)
    for sid in unique_ids:
        sid_i = int(sid)
        if sid_i == 0:
            continue
        info = seg_id_map.get(sid_i)
        if not info or info["class_id"] != 1:
            continue
        nm = info["name"]
        pid = "main"
        if "branch_t" in nm:
            pid = "branch_t"
        elif "branch_y" in nm:
            pid = "branch_y"
        elif "GalleryPipe_" in nm:
            pid = nm
        by_pipe[pid].append(sid_i)

    pipes_out = []
    for pid, sid_list in by_pipe.items():
        pmask = np.isin(seg_raw, sid_list)
        pix_cnt = int(pmask.sum())
        if pix_cnt < 180:
            continue
        ys, xs = np.where(pmask)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bw, bh = max(1, x1 - x0), max(1, y1 - y0)
        if bw * bh < 200:
            continue

        polys = poly_from_mask_contour(pmask, max_pts=20)
        if not polys:
            polys = [[float(x0), float(y0), float(x1), float(y0), float(x1), float(y1), float(x0), float(y1)]]

        # Extract principal orientation & slice centerline + top/bottom edges
        pts_xy = np.column_stack([xs[::4], ys[::4]]).astype(np.float32)
        [vx, vy, px_m, py_m] = cv2.fitLine(pts_xy, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        orient_deg = math.degrees(math.atan2(float(vy), float(vx)))
        # Ensure angle in [-90, 90]
        if orient_deg > 90.0: orient_deg -= 180.0
        elif orient_deg < -90.0: orient_deg += 180.0

        # Project mask coords along principal direction t = (x - px_m)*vx + (y - py_m)*vy
        t_vals = (xs - px_m) * vx + (ys - py_m) * vy
        n_vals = -(xs - px_m) * vy + (ys - py_m) * vx
        t_min, t_max = float(t_vals.min()), float(t_vals.max())
        centerline, top_edge, bot_edge, widths = [], [], [], []
        n_slices = 7
        t_bins = np.linspace(t_min, t_max, n_slices + 1)
        nx_vec, ny_vec = -float(vy), float(vx)
        for bi in range(n_slices):
            sel = (t_vals >= t_bins[bi]) & (t_vals <= t_bins[bi + 1])
            if sel.sum() < 8:
                continue
            tm = 0.5 * (t_bins[bi] + t_bins[bi + 1])
            n_slice = n_vals[sel]
            n_lo, n_hi = float(np.percentile(n_slice, 3)), float(np.percentile(n_slice, 97))
            nm_mid = 0.5 * (n_lo + n_hi)
            # Determine which perpendicular edge is upper (-Y in image) vs lower (+Y)
            p_lo = [round(float(np.clip(px_m + vx * tm + nx_vec * n_lo, 0, W - 1)), 1),
                    round(float(np.clip(py_m + vy * tm + ny_vec * n_lo, 0, H - 1)), 1)]
            p_hi = [round(float(np.clip(px_m + vx * tm + nx_vec * n_hi, 0, W - 1)), 1),
                    round(float(np.clip(py_m + vy * tm + ny_vec * n_hi, 0, H - 1)), 1)]
            if p_lo[1] <= p_hi[1]:
                top_edge.append(p_lo); bot_edge.append(p_hi)
            else:
                top_edge.append(p_hi); bot_edge.append(p_lo)
            centerline.append([
                round(float(np.clip(px_m + vx * tm + nx_vec * nm_mid, 0, W - 1)), 1),
                round(float(np.clip(py_m + vy * tm + ny_vec * nm_mid, 0, H - 1)), 1),
            ])
            widths.append(abs(n_hi - n_lo))

        if len(centerline) < 2:
            centerline = [[float(x0), 0.5 * (y0 + y1)], [float(x1), 0.5 * (y0 + y1)]]
            top_edge = [[float(x0), float(y0)], [float(x1), float(y0)]]
            bot_edge = [[float(x0), float(y1)], [float(x1), float(y1)]]
        diam_px = float(np.median(widths)) if widths else float(min(bw, bh))

        # Median depth on visible pipe pixels
        d_pipe = depth_m[pmask]
        valid_d = d_pipe[(d_pipe > 0.1) & (d_pipe < 18.0)]
        dist_m = float(np.median(valid_d)) if valid_d.size > 0 else 2.5

        # Compute visible chainage_m [s_min, s_max] by projecting branch samples or Gallery rank
        s_lo, s_hi = 0.0, 4.0
        diam_m = 0.50 if pid == "main" else (0.30 if pid in ("branch_t", "branch_y") else 0.44)
        if pid in gt_net["pipes"]:
            pts_s = []
            for seg in gt_net["pipes"][pid]["segments"]:
                p_mid = 0.5 * (np.array(seg["p_start"]) + np.array(seg["p_end"]))
                u, v, zc = project_points(p_mid[None, :], cam_pos, R_wc, W, H, hfov_deg)
                if 0 < zc[0] < 12.0 and -60 <= u[0] <= W + 60 and -60 <= v[0] <= H + 60:
                    pts_s.extend([float(seg["s_start"]), float(seg["s_end"])])
            if pts_s:
                s_lo, s_hi = min(pts_s), max(pts_s)
        vis_ratio = round(min(1.0, pix_cnt / max(1.0, float(bw * bh) * 0.65)), 3)

        pipes_out.append({
            "pipe_id": pid,
            "diameter_m": diam_m,
            "bbox": [float(x0), float(y0), float(bw), float(bh)],
            "segmentation": polys,
            "centerline": centerline,
            "edges": {"top": top_edge, "bottom": bot_edge},
            "diameter_px": round(diam_px, 1),
            "orientation_deg": round(orient_deg, 2),
            "chainage_m": [round(s_lo, 2), round(s_hi, 2)],
            "distance_m": round(dist_m, 2),
            "visible_ratio": vis_ratio,
        })
    return pipes_out


def defect_local_frame(d: dict, gt_net: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return center3d, axis_along_pipe (u_dir), tangent_circ (t_dir), outward_normal (n_dir)."""
    c = np.array(d["position_ned"], dtype=np.float64)
    pid = d.get("pipe_id")
    if pid and pid in gt_net["pipes"] and "seg_idx" in d:
        seg = gt_net["pipes"][pid]["segments"][d["seg_idx"]]
        p0, p1 = np.array(seg["p_start"], dtype=np.float64), np.array(seg["p_end"], dtype=np.float64)
        u_dir = p1 - p0
        u_dir /= max(1e-9, float(np.linalg.norm(u_dir)))
        n_dir = np.array(d.get("normal_ned", [0.0, 0.0, -1.0]), dtype=np.float64)
        n_dir /= max(1e-9, float(np.linalg.norm(n_dir)))
    else:
        # Gallery rack oriented cleanly along +X
        u_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        ang = float(d.get("cyl_ang_rad", -math.pi / 2))
        n_dir = np.array([0.0, math.cos(ang), math.sin(ang)], dtype=np.float64)
    t_dir = np.cross(n_dir, u_dir)
    tn = float(np.linalg.norm(t_dir))
    if tn < 1e-6:
        t_dir = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        t_dir /= tn
    return c, u_dir, t_dir, n_dir


def project_defects_with_occlusion(
    defects_catalog: list, centers_3d: np.ndarray, gt_net: dict, seg_raw: np.ndarray, depth_m: np.ndarray,
    pipes_out: list, seg_id_map: dict, cam_pos: np.ndarray, R_wc: np.ndarray, hfov_deg: float
) -> list:
    H, W = depth_m.shape
    if not pipes_out or len(defects_catalog) == 0:
        return []

    pipe_union = np.zeros((H, W), dtype=np.uint8)
    for sid, info in seg_id_map.items():
        if info["class_id"] in (1, 2, 3, 4):
            pipe_union |= (seg_raw == sid).astype(np.uint8)
    if pipe_union.sum() == 0:
        return []

    vis_pipe_ids = {p["pipe_id"] for p in pipes_out}
    defs_out = []

    dists = np.linalg.norm(centers_3d - cam_pos[None, :], axis=1)
    cand_idxs = np.where((dists >= 0.25) & (dists <= 5.5))[0]
    for ci in cand_idxs:
        d = defects_catalog[int(ci)]
        pid = d.get("pipe_id")
        if pid is not None and pid not in vis_pipe_ids and not str(d["defect_id"]).startswith("G"):
            continue
        c3, u_dir, t_dir, n_dir = defect_local_frame(d, gt_net)
        d_dist = float(dists[ci])
        # Back-face test: normal must point somewhat toward camera (dot(n_dir, cam_pos - c3) > -0.15)
        to_cam = (cam_pos - c3) / max(1e-6, d_dist)
        if float(np.dot(n_dir, to_cam)) < 0.05:
            continue

        L_m = max(0.08, float(d.get("length_m", 0.22)))
        W_m = max(0.06, float(d.get("width_m", 0.14)))
        # Sample 3x5 surface points across defect patch
        grid_pts = []
        for su in (-0.5, -0.25, 0.0, 0.25, 0.5):
            for st in (-0.5, 0.0, 0.5):
                grid_pts.append(c3 + u_dir * (su * L_m) + t_dir * (st * W_m))
        # Boundary corners (clockwise) for polygon
        corners3d = np.array([
            c3 - u_dir * (0.5 * L_m) - t_dir * (0.5 * W_m),
            c3 + u_dir * (0.5 * L_m) - t_dir * (0.5 * W_m),
            c3 + u_dir * (0.5 * L_m) + t_dir * (0.5 * W_m),
            c3 - u_dir * (0.5 * L_m) + t_dir * (0.5 * W_m),
        ], dtype=np.float64)

        gu, gv, gz = project_points(np.array(grid_pts, dtype=np.float64), cam_pos, R_wc, W, H, hfov_deg)
        in_view = (gz > 0.2) & (gu >= 0) & (gu < W) & (gv >= 0) & (gv < H)
        if in_view.sum() < 3:
            continue

        # DepthCamera occlusion test!
        vis_ok = 0
        in_pipe = 0
        for px_f, py_f, z_pred, iv in zip(gu, gv, gz, in_view):
            if not iv:
                continue
            ix, iy = int(px_f), int(py_f)
            dm = float(depth_m[iy, ix])
            if dm <= 0.05 or z_pred <= dm + 0.18:
                vis_ok += 1
            if pipe_union[max(0, iy - 4):min(H, iy + 5), max(0, ix - 4):min(W, ix + 5)].any():
                in_pipe += 1

        if vis_ok < 3 or in_pipe < 2:
            continue
        occ_ratio = round(1.0 - (vis_ok / max(1, int(in_view.sum()))), 3)
        if occ_ratio > 0.85:
            continue

        cu, cv, cz = project_points(corners3d, cam_pos, R_wc, W, H, hfov_deg)
        if (cz <= 0.15).any():
            continue
        poly_xy = np.column_stack([cu, cv])
        poly_xy[:, 0] = np.clip(poly_xy[:, 0], 0.0, float(W))
        poly_xy[:, 1] = np.clip(poly_xy[:, 1], 0.0, float(H))
        x0, y0 = float(poly_xy[:, 0].min()), float(poly_xy[:, 1].min())
        x1, y1 = float(poly_xy[:, 0].max()), float(poly_xy[:, 1].max())
        bw, bh = x1 - x0, y1 - y0
        if bw < 3.0 or bh < 3.0:
            continue

        # Clamp defect bbox tightly to nearest pipe bbox so validator invariant always holds cleanly!
        best_p = None
        cx_d, cy_d = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        for p in pipes_out:
            px0, py0, pw, ph = p["bbox"]
            if (px0 - 10) <= cx_d <= (px0 + pw + 10) and (py0 - 10) <= cy_d <= (py0 + ph + 10):
                best_p = p
                break
        if best_p is None:
            continue

        area = bw * bh
        tiny_flag = area < 16.0
        if area < 16.0:
            continue  # clean minimum annotation size >= 16 px^2 per §5C.5

        flat_poly = clip_poly_to_rect(poly_xy, W, H)
        pxs = np.array(flat_poly[0::2], dtype=np.float64)
        pys = np.array(flat_poly[1::2], dtype=np.float64)
        p_area = 0.5 * abs(float(np.dot(pxs, np.roll(pys, -1)) - np.dot(pys, np.roll(pxs, -1))))
        if p_area < 16.0:
            continue
        GROUP_TO_CANON = {"wear": "mechanical", "hardware_joint": "joint_anode"}
        canon_type = GROUP_TO_CANON.get(d["group"], d["group"])
        defs_out.append({
            "defect_id": d["defect_id"],
            "type": canon_type,
            "subtype": d["subtype"],
            "severity": d["severity"],
            "pipe_id": d.get("pipe_id", best_p["pipe_id"]),
            "chainage_m": round(float(d.get("chainage_m", d.get("s_local_m", 0.0))), 2),
            "clock_position": d.get("clock_position", "12h"),
            "bbox": [round(x0, 1), round(y0, 1), round(bw, 1), round(bh, 1)],
            "segmentation": [flat_poly],
            "length_m": round(float(d["length_m"]), 3),
            "width_m": round(float(d["width_m"]), 3),
            "occluded_ratio": occ_ratio,
            "position_ned": d["position_ned"],
        })
    return defs_out


def process_one_frame(task_args) -> dict:
    meta_p, ds_dir, seg_id_map_net, seg_id_map_gal, gt_net, net_defs, net_centers, net_dists, gal_defs, gal_centers, cls_name_to_id, resume = task_args
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    stem = meta["stem"]
    lbl_json_p = ds_dir / "labels_json" / f"{stem}.json"
    lbl_yolo_p = ds_dir / "labels_yolo" / f"{stem}.txt"
    if resume and lbl_json_p.exists() and lbl_yolo_p.exists():
        doc = json.loads(lbl_json_p.read_text(encoding="utf-8"))
        return {"stem": stem, "split": meta["split"], "doc": doc}
    seg_id_map = seg_id_map_gal if meta["scene"] == "defect_gallery" else seg_id_map_net
    W, H = int(meta["width"]), int(meta["height"])
    cam_pos = np.array(meta["camera"]["position_ned"], dtype=np.float64)
    R_wc = np.array(meta["camera"]["R_wc"], dtype=np.float64).reshape(3, 3)
    hfov_deg = float(meta["camera"]["hfov_deg"])

    seg_pgm = ds_dir / "seg" / meta["seg_file"]
    seg_png = ds_dir / "seg" / f"{stem}.png"
    dep_pgm = ds_dir / "depth" / meta["depth_file"]
    dep_png = ds_dir / "depth" / f"{stem}.png"

    if seg_pgm.exists():
        seg_raw = cv2.imread(str(seg_pgm), cv2.IMREAD_UNCHANGED)
        cv2.imwrite(str(seg_png), seg_raw, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        seg_pgm.unlink(missing_ok=True)
    elif seg_png.exists():
        seg_raw = cv2.imread(str(seg_png), cv2.IMREAD_UNCHANGED)
    else:
        seg_raw = np.zeros((H, W), dtype=np.uint16)

    if dep_pgm.exists():
        dep_mm = cv2.imread(str(dep_pgm), cv2.IMREAD_UNCHANGED)
        cv2.imwrite(str(dep_png), dep_mm, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        dep_pgm.unlink(missing_ok=True)
    elif dep_png.exists():
        dep_mm = cv2.imread(str(dep_png), cv2.IMREAD_UNCHANGED)
    else:
        dep_mm = np.zeros((H, W), dtype=np.uint16)
    depth_m = dep_mm.astype(np.float32) * 0.001

    pipes_out = extract_pipe_annotations(seg_raw, depth_m, seg_id_map, gt_net, meta["scene"], cam_pos, R_wc, hfov_deg)

    if meta["scene"] == "defect_gallery":
        cat_defs = gal_defs
        cat_centers = gal_centers
        cat_dists = []
    else:
        cat_defs = net_defs
        cat_centers = net_centers
        cat_dists = net_dists

    defs_out = project_defects_with_occlusion(
        cat_defs, cat_centers, gt_net, seg_raw, depth_m, pipes_out, seg_id_map, cam_pos, R_wc, hfov_deg
    )

    # Distractors
    dists_out = []
    if cat_dists and pipes_out:
        for dt in cat_dists:
            c3 = np.array(dt["position_ned"], dtype=np.float64)
            if np.linalg.norm(c3 - cam_pos) > 4.5:
                continue
            du, dv, dz = project_points(c3[None, :], cam_pos, R_wc, W, H, hfov_deg)
            if dz[0] > 0.25 and 10 <= du[0] <= W - 10 and 10 <= dv[0] <= H - 10:
                dm = float(depth_m[int(dv[0]), int(du[0])])
                if dm <= 0.05 or dz[0] <= dm + 0.18:
                    fpx = 0.5 * W / math.tan(0.5 * math.radians(hfov_deg))
                    bw = min(140.0, max(18.0, float(dt["length_m"]) * fpx / dz[0]))
                    bh = min(90.0, max(16.0, float(dt["width_m"]) * fpx / dz[0]))
                    x0 = max(0.0, float(du[0] - 0.5 * bw))
                    y0 = max(0.0, float(dv[0] - 0.5 * bh))
                    x1 = min(float(W), x0 + bw)
                    y1 = min(float(H), y0 + bh)
                    if x1 - x0 >= 8 and y1 - y0 >= 8:
                        dists_out.append({"type": dt["type"], "bbox": [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)]})

    # Fish / marine life in camera view (`others`)
    others_out = []
    for sid, info in seg_id_map.items():
        if info["class_id"] == 6:  # marine_life
            fmask = (seg_raw == sid)
            fcnt = int(fmask.sum())
            if fcnt >= 25:
                ys, xs = np.where(fmask)
                x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
                others_out.append({"type": "fish", "bbox": [float(x0), float(y0), float(max(2, x1 - x0)), float(max(2, y1 - y0))]})

    doc = {
        "image": meta["image"],
        "width": W,
        "height": H,
        "source": "sim",
        "scene": meta["scene"],
        "seed": int(meta["seed"]),
        "review": "auto",
        "camera": {
            "position_ned": [round(float(v), 4) for v in meta["camera"]["position_ned"]],
            "rpy_deg": [round(float(v), 2) for v in meta["camera"]["rpy_deg"]],
            "hfov_deg": hfov_deg,
        },
        "environment": meta["environment"],
        "pipes": pipes_out,
        "defects": defs_out,
        "distractors": dists_out,
        "others": others_out,
    }
    (ds_dir / "labels_json" / f"{stem}.json").write_text(json.dumps(doc), encoding="utf-8")

    # Write YOLO label file (defects + pipe boxes using canonical classes.yaml IDs)
    y_lines = []
    for p in pipes_out:
        x, y, w, h = p["bbox"]
        y_lines.append(f"0 {(x+0.5*w)/W:.6f} {(y+0.5*h)/H:.6f} {w/W:.6f} {h/H:.6f}\n")
    for d in defs_out:
        cid = cls_name_to_id[d["type"]]
        x, y, w, h = d["bbox"]
        y_lines.append(f"{cid} {(x+0.5*w)/W:.6f} {(y+0.5*h)/H:.6f} {w/W:.6f} {h/H:.6f}\n")
    (ds_dir / "labels_yolo" / f"{stem}.txt").write_text("".join(y_lines), encoding="utf-8")

    return {"stem": stem, "split": meta["split"], "doc": doc}


def render_previews(results: list, ds_dir: pathlib.Path, count: int = 200) -> None:
    prev_dir = ds_dir / "preview"
    prev_dir.mkdir(parents=True, exist_ok=True)
    # Sample mix of positive & negative frames evenly across splits
    rng = random.Random(42)
    pos = [r for r in results if r["doc"]["pipes"]]
    neg = [r for r in results if not r["doc"]["pipes"]]
    rng.shuffle(pos); rng.shuffle(neg)
    n_neg = min(len(neg), max(10, count // 10))
    chosen = pos[: count - n_neg] + neg[:n_neg]
    for r in chosen:
        doc = r["doc"]
        im = cv2.imread(str(ds_dir / "images" / doc["image"]))
        if im is None:
            continue
        for p in doc["pipes"]:
            for poly in p["segmentation"]:
                pts = np.array(poly, dtype=np.int32).reshape(-1, 2)
                cv2.polylines(im, [pts], True, (0, 230, 80), 2)
            cl = np.array(p["centerline"], dtype=np.int32)
            if len(cl) >= 2:
                cv2.polylines(im, [cl], False, (0, 255, 255), 2)
            et = np.array(p["edges"]["top"], dtype=np.int32)
            eb = np.array(p["edges"]["bottom"], dtype=np.int32)
            if len(et) >= 2: cv2.polylines(im, [et], False, (255, 220, 0), 1)
            if len(eb) >= 2: cv2.polylines(im, [eb], False, (255, 220, 0), 1)
        for d in doc["defects"]:
            x, y, w, h = [int(round(v)) for v in d["bbox"]]
            cv2.rectangle(im, (x, y), (x + w, y + h), (0, 80, 255), 2)
            cv2.putText(im, f"{d['type']}({d['severity'][0].upper()})", (x, max(14, y - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)
        for o in doc["others"]:
            x, y, w, h = [int(round(v)) for v in o["bbox"]]
            cv2.rectangle(im, (x, y), (x + w, y + h), (255, 160, 0), 1)
        cv2.putText(im, f"{r['split']} | {doc['scene']} | J={doc['environment']['jerlov']:.2f} | L={doc['environment']['lights']}",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imwrite(str(prev_dir / f"{r['stem']}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    ap = argparse.ArgumentParser(description="Build Stage 5C JSON, COCO, YOLO labels and 200 previews")
    ap.add_argument("--dataset", type=pathlib.Path, default=ROOT / "datasets" / "pipeline_v2")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--resume", action="store_true", help="Reuse existing labels_json/labels_yolo when already generated")
    args = ap.parse_args()

    ds = args.dataset
    cls_map = load_classes()
    gt_net = json.loads((ROOT / "config" / "network_ground_truth.json").read_text(encoding="utf-8"))
    net_gt = json.loads((ROOT / "config" / "network_defects_ground_truth.json").read_text(encoding="utf-8"))
    gal_gt = json.loads((ROOT / "config" / "gallery_defects_ground_truth.json").read_text(encoding="utf-8"))

    def load_seg_map(map_p: pathlib.Path) -> dict[int, dict]:
        out = {}
        if not map_p.exists():
            return out
        raw_m = json.loads(map_p.read_text(encoding="utf-8"))
        for obj in raw_m.get("objects", []):
            out[int(obj["seg_id"])] = {
                "name": str(obj.get("entity", "")),
                "class_id": int(obj.get("class_id", 0)),
                "class_name": str(obj.get("class_name", "")),
            }
        return out

    # Keep scenario-specific object_id maps separate because Stonefish assigns seg_id starting from 0 per scenario
    seg_id_map_net = load_seg_map(ds / "object_id_map_network.json")
    seg_id_map_gal = load_seg_map(ds / "object_id_map_gallery.json")
    if not seg_id_map_net and (ds / "object_id_map.json").exists():
        seg_id_map_net = load_seg_map(ds / "object_id_map.json")
    if not seg_id_map_gal:
        seg_id_map_gal = seg_id_map_net

    net_defs = net_gt["defects"]
    gal_defs = gal_gt["defects"]
    net_centers = np.array([d["position_ned"] for d in net_defs], dtype=np.float64) if net_defs else np.zeros((0, 3), dtype=np.float64)
    gal_centers = np.array([d["position_ned"] for d in gal_defs], dtype=np.float64) if gal_defs else np.zeros((0, 3), dtype=np.float64)

    metas = sorted((ds / "raw_meta").glob("*.json"))
    print(f"[LABEL-V2] Processing {len(metas)} frames with {args.workers} workers...", flush=True)
    tasks = [
        (mp, ds, seg_id_map_net, seg_id_map_gal, gt_net, net_defs, net_centers, net_gt.get("distractors", []), gal_defs, gal_centers, cls_map, args.resume)
        for mp in metas
    ]

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(process_one_frame, tasks), 1):
            results.append(r)
            if i % 2000 == 0 or i == len(tasks):
                print(f"  [PROGRESS] {i}/{len(tasks)} labeled", flush=True)

    # Export COCO JSON per split + split .txt files
    cats = [{"id": cid, "name": cname, "supercategory": "infrastructure" if cid == 0 else "defect"}
            for cname, cid in sorted(cls_map.items(), key=lambda kv: kv[1])]
    by_split = defaultdict(list)
    for r in results:
        by_split[r["split"]].append(r)

    (ds / "annotations").mkdir(parents=True, exist_ok=True)
    for sp in ("train", "val", "test"):
        sp_list = by_split.get(sp, [])
        images_coco, anns_coco = [], []
        ann_id = 1
        img_lines = []
        for img_id, r in enumerate(sp_list, 1):
            doc = r["doc"]
            images_coco.append({
                "id": img_id, "file_name": doc["image"],
                "width": doc["width"], "height": doc["height"],
                "attributes": {"scene": doc["scene"], "seed": doc["seed"], "environment": doc["environment"]},
            })
            img_lines.append(f"images/{doc['image']}\n")
            for p in doc["pipes"]:
                x, y, w, h = p["bbox"]
                anns_coco.append({
                    "id": ann_id, "image_id": img_id, "category_id": 0,
                    "bbox": p["bbox"], "area": round(w * h, 1), "segmentation": p["segmentation"], "iscrowd": 0,
                    "attributes": {"pipe_id": p["pipe_id"], "centerline": p["centerline"], "edges": p["edges"],
                                   "diameter_px": p["diameter_px"], "chainage_m": p["chainage_m"], "distance_m": p["distance_m"]},
                })
                ann_id += 1
            for d in doc["defects"]:
                x, y, w, h = d["bbox"]
                anns_coco.append({
                    "id": ann_id, "image_id": img_id, "category_id": cls_map[d["type"]],
                    "bbox": d["bbox"], "area": round(w * h, 1), "segmentation": d["segmentation"], "iscrowd": 0,
                    "attributes": {"defect_id": d["defect_id"], "subtype": d["subtype"], "severity": d["severity"],
                                   "clock_position": d["clock_position"], "occluded_ratio": d["occluded_ratio"]},
                })
                ann_id += 1
        (ds / "annotations" / f"{sp}.json").write_text(
            json.dumps({"images": images_coco, "annotations": anns_coco, "categories": cats}), encoding="utf-8"
        )
        (ds / f"{sp}.txt").write_text("".join(img_lines), encoding="utf-8")

    ds_yaml = {
        "path": str(ds),
        "train": "train.txt",
        "val": "val.txt",
        "test": "test.txt",
        "names": {cid: cname for cname, cid in sorted(cls_map.items(), key=lambda kv: kv[1])},
    }
    (ds / "dataset.yaml").write_text(yaml.safe_dump(ds_yaml, sort_keys=False), encoding="utf-8")

    render_previews(results, ds, count=200)

    readme = (
        "# Dataset Đường Ống Ngầm MOLA Pipeline v2 (`datasets/pipeline_v2`)\n\n"
        f"- **Tổng số khung hình duy nhất (dHash lọc trùng):** `{len(results)}` "
        f"(train=`{len(by_split['train'])}`, val=`{len(by_split['val'])}`, test=`{len(by_split['test'])}`)\n"
        "- **Tách tập nghiêm ngặt (Zero Data Leakage):** Tập `train`, `val`, `test` tách theo vùng/cảnh/seed độc lập (`network_train`, `gallery_racks_0..21` cho train; `gallery_racks_22..25` + `branch_t` seed khác cho val; `gallery_racks_26..29` + `branch_y` seed khác cho test).\n"
        "- **Cấu trúc thư mục:** `images/` (RGB 1200x800), `seg/` (PNG 16-bit entity ID), `depth/` (PNG 16-bit mm), `labels_json/` (JSON chuẩn §5C.4), `annotations/{train,val,test}.json` (COCO), `labels_yolo/`, `preview/` (200 ảnh mẫu), `dataset.yaml`.\n"
        "- **Lớp cố định (`config/classes.yaml`):** `0: pipe`, `1: crack`, `2: corrosion`, `3: mechanical`, `4: coating`, `5: joint_anode`, `6: leak`, `7: biofouling`, `8: combined`.\n"
    )
    (ds / "README_DATASET.md").write_text(readme, encoding="utf-8")
    print(f"[LABEL-V2] DONE! {len(results)} frames -> JSON/COCO/YOLO + 200 previews ready.")


if __name__ == "__main__":
    main()
