#!/usr/bin/env python3
"""
Stage 5.1 & 5B Anchor-Free Underwater Defect Detector (`ai/train_defect_detector.py`).
Multi-scale CSP-DSConv FPN detector trained from scratch on RTX 4070 SUPER (CUDA AMP).
Exports clean ONNX `[1, N_anchors, 4 + 1 + 8]` (xywh pixel coords on 480x320, obj_prob, cls_probs[8]).
Supports:
  - Standard sim training on datasets/pipeline_v2 -> ai/models/defect_detector.onnx
  - Evaluation overall + stratified across 4 turbidity bins + confusion matrix + loss curves
  - Stage 5B 4-config modes (--weights-init for fine-tuning, --extra-dataset for mixed training)
"""

import argparse
import concurrent.futures
import hashlib
import json
import math
import pathlib
import random
from collections import defaultdict

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFECT_NAMES = ["crack", "corrosion", "mechanical", "coating", "joint_anode", "leak", "biofouling", "combined"]


class ConvBNAct(nn.Module):
    def __init__(self, c1, c2, k=3, s=1, p=None):
        super().__init__()
        if p is None:
            p = k // 2
        self.net = nn.Sequential(
            nn.Conv2d(c1, c2, k, s, p, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class ResDS(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cv = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, c, 1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.cv(x))


class DecoupledHead(nn.Module):
    def __init__(self, ch: int, nc: int):
        super().__init__()
        self.reg_net = nn.Sequential(ConvBNAct(ch, ch, 3, 1, 1), ConvBNAct(ch, ch, 3, 1, 1), nn.Conv2d(ch, 4, 1))
        det_cls = nn.Conv2d(ch, 1 + nc, 1)
        with torch.no_grad():
            det_cls.bias[0].fill_(-3.2)
            det_cls.bias[1:].fill_(-2.19)
        self.cls_net = nn.Sequential(ConvBNAct(ch, ch, 3, 1, 1), ConvBNAct(ch, ch, 3, 1, 1), det_cls)

    def forward(self, x):
        return torch.cat([self.reg_net(x), self.cls_net(x)], dim=1)


class TinyUnderwaterYOLO(nn.Module):
    def __init__(self, num_classes: int = 8, in_w: int = 480, in_h: int = 320):
        super().__init__()
        self.num_classes = num_classes
        self.in_w = in_w
        self.in_h = in_h

        self.stem = nn.Sequential(ConvBNAct(3, 32, 3, 2), ConvBNAct(32, 64, 3, 2), ResDS(64))   # /4
        self.s8 = nn.Sequential(ConvBNAct(64, 96, 3, 2), ResDS(96), ResDS(96))                 # /8
        self.s16 = nn.Sequential(ConvBNAct(96, 160, 3, 2), ResDS(160), ResDS(160))             # /16
        self.s32 = nn.Sequential(ConvBNAct(160, 224, 3, 2), ResDS(224), ResDS(224))            # /32

        # Top-down FPN lateral fusion down to /4 high-res grid for small crack/corrosion defects
        self.lat16 = ConvBNAct(224 + 160, 128, 1, 1, 0)
        self.lat8 = ConvBNAct(128 + 96, 96, 1, 1, 0)
        self.lat4 = ConvBNAct(96 + 64, 64, 1, 1, 0)

        # Decoupled detection heads per FPN level (reg=4, obj=1, cls=8)
        self.head4 = DecoupledHead(64, num_classes)
        self.head8 = DecoupledHead(96, num_classes)
        self.head16 = DecoupledHead(128, num_classes)
        self.head32 = DecoupledHead(224, num_classes)

    def forward_raw(self, x):
        x4 = self.stem(x)
        p3 = self.s8(x4)
        p4 = self.s16(p3)
        p5 = self.s32(p4)

        u4 = F.interpolate(p5, size=p4.shape[2:], mode="nearest")
        f4 = self.lat16(torch.cat([u4, p4], dim=1))
        u3 = F.interpolate(f4, size=p3.shape[2:], mode="nearest")
        f3 = self.lat8(torch.cat([u3, p3], dim=1))
        u2 = F.interpolate(f3, size=x4.shape[2:], mode="nearest")
        f2 = self.lat4(torch.cat([u2, x4], dim=1))

        return [self.head4(f2), self.head8(f3), self.head16(f4), self.head32(p5)]

    def forward(self, x):
        # Decoded YOLOv5-style ONNX forward: [B, N_total, 4 + 1 + nc] in pixel units of (in_w, in_h)
        feats = self.forward_raw(x)
        strides = (4.0, 8.0, 16.0, 32.0)
        out_list = []
        for f, st in zip(feats, strides):
            B, C, gh, gw = f.shape
            f = f.permute(0, 2, 3, 1).contiguous()
            gy, gx = torch.meshgrid(
                torch.arange(gh, device=x.device, dtype=x.dtype),
                torch.arange(gw, device=x.device, dtype=x.dtype),
                indexing="ij",
            )
            cx = (gx[None, ..., None] + torch.sigmoid(f[..., 0:1]) * 2.0 - 0.5) * st
            cy = (gy[None, ..., None] + torch.sigmoid(f[..., 1:2]) * 2.0 - 0.5) * st
            sw = torch.sigmoid(f[..., 2:3]) * 2.0
            sh = torch.sigmoid(f[..., 3:4]) * 2.0
            bw = torch.clamp((sw * sw) * (st * 4.0), min=2.0, max=float(self.in_w))
            bh = torch.clamp((sh * sh) * (st * 4.0), min=2.0, max=float(self.in_h))
            obj = torch.sigmoid(f[..., 4:5])
            cls_p = torch.sigmoid(f[..., 5:])
            decoded = torch.cat([cx, cy, bw, bh, obj, cls_p], dim=-1).reshape(B, gh * gw, C)
            out_list.append(decoded)
        return torch.cat(out_list, dim=1)


CLASS_NAME_TO_ID = {n: i for i, n in enumerate(DEFECT_NAMES)}
CLASS_ALIAS = {"wear": "mechanical"}


class DefectDataset(Dataset):
    def __init__(self, entries: list, in_w: int, in_h: int, augment: bool, use_visible_only: bool = False):
        self.entries = entries
        self.in_w = in_w
        self.in_h = in_h
        self.augment = augment

        # Pre-parse boxes into RAM once (use optically visible subset when requested)
        self.all_boxes: list[np.ndarray] = []
        for entry in entries:
            lbl_p = entry[1]
            vis_boxes = entry[3] if len(entry) > 3 else None
            if use_visible_only and vis_boxes is not None:
                self.all_boxes.append(np.array(vis_boxes, dtype=np.float32) if vis_boxes else np.zeros((0, 5), dtype=np.float32))
                continue
            boxes = []
            if lbl_p.exists():
                for line in lbl_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    toks = line.strip().split()
                    if len(toks) < 5:
                        continue
                    cid = int(float(toks[0]))
                    if cid == 0 or cid > 8:
                        continue
                    xc, yc, bw, bh = map(float, toks[1:5])
                    if bw > 0.005 and bh > 0.005:
                        boxes.append([cid - 1, xc, yc, bw, bh])
            self.all_boxes.append(np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 5), dtype=np.float32))

        self.imgs_mm = None
        if len(entries) >= 100:
            c_root = pathlib.Path("E:/mola_datasets/v2_cache") if pathlib.Path("E:/mola_datasets").exists() else (ROOT / "datasets" / ".cache")
            c_root.mkdir(parents=True, exist_ok=True)
            sig = f"{len(entries)}_{entries[0][0]}_{entries[-1][0]}_{in_w}x{in_h}"
            dhash = hashlib.md5(sig.encode()).hexdigest()[:10]
            img_npy = c_root / f"det_{dhash}_imgs.npy"
            if not img_npy.exists():
                print(f"[DET] Caching {len(entries)} resized frames ({in_w}x{in_h}) -> {img_npy.name}...", flush=True)
                mm = np.lib.format.open_memmap(str(img_npy), mode="w+", dtype=np.uint8, shape=(len(entries), in_h, in_w, 3))

                def _load_im(item):
                    i, entry = item
                    im = cv2.imread(str(entry[0]))
                    if im is None:
                        mm[i] = 0
                    else:
                        mm[i] = cv2.resize(im, (in_w, in_h), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]

                with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
                    list(ex.map(_load_im, enumerate(entries)))
                mm.flush()
                del mm
            self.imgs_mm = np.load(str(img_npy), mmap_mode="r")

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        jerlov = self.entries[idx][2]
        if self.imgs_mm is not None:
            im_r = np.array(self.imgs_mm[idx], copy=True)
        else:
            img_p = self.entries[idx][0]
            im = cv2.imread(str(img_p))
            if im is None:
                im = np.zeros((self.in_h, self.in_w, 3), dtype=np.uint8)
            im_r = cv2.resize(im, (self.in_w, self.in_h), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]

        boxes_arr = self.all_boxes[idx].copy()

        if self.augment and random.random() < 0.5:
            im_r = np.ascontiguousarray(im_r[:, ::-1, :])
            if len(boxes_arr):
                boxes_arr[:, 1] = 1.0 - boxes_arr[:, 1]

        x = torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1)
        return x, boxes_arr, jerlov


def collate_det(batch):
    xs = torch.stack([b[0] for b in batch], dim=0)
    boxes_list = [torch.from_numpy(b[1]) for b in batch]
    jerlovs = [float(b[2]) for b in batch]
    return xs, boxes_list, jerlovs


def gather_entries(ds_dir: pathlib.Path, split_txt: str, remap_0_indexed_to_defect: bool = False) -> list:
    txt_p = ds_dir / split_txt
    if not txt_p.exists():
        return []
    lbl_root = ds_dir / "labels_yolo"
    json_root = ds_dir / "labels_json"
    rels = [r.strip() for r in txt_p.read_text(encoding="utf-8").splitlines() if r.strip()]

    def _one(rel: str):
        ip = ds_dir / rel
        stem = pathlib.Path(rel).stem
        lp = lbl_root / f"{stem}.txt"
        jp = json_root / f"{stem}.json"
        jv = 0.34
        vis_boxes = None
        if jp.exists():
            try:
                doc = json.loads(jp.read_text(encoding="utf-8"))
                env = doc.get("environment", {})
                jv = float(env.get("jerlov", 0.34))
                cam_pos = doc.get("camera", {}).get("position_ned")
                if cam_pos is not None and "lights" in env:
                    W = max(1.0, float(doc.get("width", 1200)))
                    H = max(1.0, float(doc.get("height", 800)))
                    lon = (env["lights"] != "off")
                    sun = float(env.get("sun_elev_deg", 2.0))
                    vmax = (5.0 - 4.0 * jv) if lon else (1.8 if (jv < 0.35 and sun > 20.0) else 0.0)
                    cp = np.array(cam_pos, dtype=np.float64)
                    vb = []
                    for d in doc.get("defects", []):
                        cname = CLASS_ALIAS.get(d.get("type", ""), d.get("type", ""))
                        cid = CLASS_NAME_TO_ID.get(cname)
                        if cid is None:
                            continue
                        pned = np.array(d["position_ned"], dtype=np.float64)
                        if float(np.linalg.norm(pned - cp)) > vmax:
                            continue
                        bx, by, bw, bh = [float(v) for v in d["bbox"]]
                        if max(bw, bh) < 20.0:
                            continue
                        vb.append([float(cid), (bx + 0.5 * bw) / W, (by + 0.5 * bh) / H, bw / W, bh / H])
                    vis_boxes = vb
            except Exception:
                pass
        return (ip, lp, jv, vis_boxes)

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        return list(ex.map(_one, rels))


def compute_loss(feats, boxes_list, in_w: int, in_h: int, nc: int, device):
    strides = (4.0, 8.0, 16.0, 32.0)
    lvl_bals = (2.0, 1.5, 1.0, 0.6)
    pos_ws = (24.0, 12.0, 8.0, 6.0)
    total_obj = torch.tensor(0.0, device=device)
    total_cls = torch.tensor(0.0, device=device)
    total_box = torch.tensor(0.0, device=device)
    n_pos_tot = 0

    bce_logits = nn.BCEWithLogitsLoss(reduction="none")

    for lvl_i, (f, st, lbal, pwt) in enumerate(zip(feats, strides, lvl_bals, pos_ws)):
        B, C, gh, gw = f.shape
        f = f.permute(0, 2, 3, 1).contiguous()  # [B, gh, gw, 5+nc]
        p_msk_np = np.zeros((B, gh, gw), dtype=bool)
        t_box_np = np.zeros((B, gh, gw, 4), dtype=np.float32)
        t_cls_np = np.zeros((B, gh, gw, nc), dtype=np.float32)

        gy_grid, gx_grid = torch.meshgrid(
            torch.arange(gh, device=device, dtype=torch.float32),
            torch.arange(gw, device=device, dtype=torch.float32),
            indexing="ij",
        )

        for bi, bxs in enumerate(boxes_list):
            if bxs.numel() == 0:
                continue
            for row in bxs.numpy():
                cid = int(row[0])
                if cid < 0 or cid >= nc:
                    continue
                xc_px = float(row[1]) * in_w
                yc_px = float(row[2]) * in_h
                bw_px = max(4.0, float(row[3]) * in_w)
                bh_px = max(4.0, float(row[4]) * in_h)
                ms = max(bw_px, bh_px)
                if lvl_i == 0 and ms > 28.0:
                    continue
                if lvl_i == 1 and (ms <= 18.0 or ms > 68.0):
                    continue
                if lvl_i == 2 and (ms <= 48.0 or ms > 150.0):
                    continue
                if lvl_i == 3 and ms <= 110.0:
                    continue

                fx = xc_px / st
                fy = yc_px / st
                gx = int(np.clip(fx, 0, gw - 1))
                gy = int(np.clip(fy, 0, gh - 1))
                cand_cells = [(gx, gy)]
                if ms >= 1.2 * st:
                    dx_off = -1 if (fx - gx) < 0.5 else 1
                    dy_off = -1 if (fy - gy) < 0.5 else 1
                    cand_cells.append((gx + dx_off, gy))
                    cand_cells.append((gx, gy + dy_off))
                for nx, ny in cand_cells:
                    if 0 <= nx < gw and 0 <= ny < gh:
                        p_msk_np[bi, ny, nx] = True
                        t_box_np[bi, ny, nx] = (xc_px, yc_px, bw_px, bh_px)
                        t_cls_np[bi, ny, nx] = 0.0
                        t_cls_np[bi, ny, nx, cid] = 1.0

        pos_mask = torch.from_numpy(p_msk_np).to(device, non_blocking=True)
        target_box = torch.from_numpy(t_box_np).to(device, non_blocking=True)
        target_cls = torch.from_numpy(t_cls_np).to(device, non_blocking=True)
        target_obj = torch.zeros((B, gh, gw), device=device, dtype=torch.float32)
        n_pos = int(p_msk_np.sum())

        if n_pos > 0:
            n_pos_tot += n_pos
            pf = f[pos_mask].float()
            gx_p = gx_grid[None, ...].expand(B, -1, -1)[pos_mask]
            gy_p = gy_grid[None, ...].expand(B, -1, -1)[pos_mask]
            pcx = (gx_p + torch.sigmoid(pf[:, 0]) * 2.0 - 0.5) * st
            pcy = (gy_p + torch.sigmoid(pf[:, 1]) * 2.0 - 0.5) * st
            sw = torch.sigmoid(pf[:, 2]) * 2.0
            sh = torch.sigmoid(pf[:, 3]) * 2.0
            pbw = torch.clamp((sw * sw) * (st * 4.0), min=2.0, max=float(in_w))
            pbh = torch.clamp((sh * sh) * (st * 4.0), min=2.0, max=float(in_h))

            tb = target_box[pos_mask].float()
            px1, py1, px2, py2 = pcx - 0.5 * pbw, pcy - 0.5 * pbh, pcx + 0.5 * pbw, pcy + 0.5 * pbh
            gx1, gy1, gx2, gy2 = tb[:, 0] - 0.5 * tb[:, 2], tb[:, 1] - 0.5 * tb[:, 3], tb[:, 0] + 0.5 * tb[:, 2], tb[:, 1] + 0.5 * tb[:, 3]
            ix1, iy1 = torch.max(px1, gx1), torch.max(py1, gy1)
            ix2, iy2 = torch.min(px2, gx2), torch.min(py2, gy2)
            inter = torch.clamp(ix2 - ix1, min=0.0) * torch.clamp(iy2 - iy1, min=0.0)
            union = pbw * pbh + tb[:, 2] * tb[:, 3] - inter + 1e-6
            iou = inter / union
            cx1, cy1 = torch.min(px1, gx1), torch.min(py1, gy1)
            cx2, cy2 = torch.max(px2, gx2), torch.max(py2, gy2)
            c_area = torch.clamp(cx2 - cx1, min=1e-2) * torch.clamp(cy2 - cy1, min=1e-2)
            giou = iou - (c_area - union) / c_area
            total_box = total_box + (1.0 - giou).mean()
            cls_tgt = target_cls[pos_mask].float()
            cls_w = torch.where(cls_tgt > 0.5, 3.0, 1.0)
            total_cls = total_cls + (bce_logits(pf[:, 5:], cls_tgt) * cls_w).mean()
            target_obj[pos_mask] = (0.25 + 0.75 * iou.detach()).clamp(min=0.10, max=1.0).float()

        pos_w = torch.where(pos_mask, pwt, 1.0)
        total_obj = total_obj + lbal * (bce_logits(f[..., 4].float(), target_obj) * pos_w).mean()

    return 3.0 * total_box + 1.5 * total_obj + 1.5 * total_cls, n_pos_tot


def nms_predictions(preds_row: np.ndarray, conf_th: float = 0.25, iou_th: float = 0.45):
    """preds_row: [N, 13] -> list of (x1, y1, x2, y2, score, cls_id)."""
    obj = preds_row[:, 4]
    cls_probs = preds_row[:, 5:]
    cls_ids = np.argmax(cls_probs, axis=1)
    scores = obj * cls_probs[np.arange(len(preds_row)), cls_ids]
    keep = scores >= conf_th
    if not np.any(keep):
        return []
    sub = preds_row[keep]
    sc = scores[keep]
    cids = cls_ids[keep]
    x1 = sub[:, 0] - 0.5 * sub[:, 2]
    y1 = sub[:, 1] - 0.5 * sub[:, 3]
    bw = sub[:, 2]
    bh = sub[:, 3]
    boxes_xywh = np.column_stack([x1, y1, bw, bh]).tolist()
    idxs = cv2.dnn.NMSBoxes(boxes_xywh, sc.tolist(), conf_th, iou_th)
    out = []
    if len(idxs) > 0:
        for ii in idxs.flatten():
            out.append((float(x1[ii]), float(y1[ii]), float(x1[ii] + bw[ii]), float(y1[ii] + bh[ii]), float(sc[ii]), int(cids[ii])))
    return out


def compute_ap(recalls, precisions) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_detector(model, loader, in_w: int, in_h: int, nc: int, device, conf_th: float = 0.25):
    model.eval()
    # Per class predictions & GTs across all samples and turbidity buckets
    preds_by_cls = defaultdict(list)  # cid -> [(score, matched)]
    gts_by_cls = defaultdict(int)
    cm = np.zeros((nc + 1, nc + 1), dtype=np.int64)  # +1 for background

    turb_stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    with torch.no_grad():
        for xs, boxes_list, jerlovs in loader:
            xs = xs.to(device, non_blocking=True).float() * (1.0 / 255.0)
            out = model(xs).cpu().numpy()
            for bi in range(xs.size(0)):
                jv = jerlovs[bi]
                tbin = "clear" if jv < 0.25 else "moderate" if jv < 0.60 else "heavy" if jv < 0.88 else "storm"
                dets_all = sorted(nms_predictions(out[bi], conf_th=0.05, iou_th=0.45), key=lambda d: d[4], reverse=True)[:60]
                gt_bxs = boxes_list[bi].numpy()
                gt_xyxy = []
                gt_used_ap = []
                gt_used_op = []
                for row in gt_bxs:
                    cid = int(row[0])
                    xc, yc, bw, bh = row[1] * in_w, row[2] * in_h, row[3] * in_w, row[4] * in_h
                    gt_xyxy.append((cid, xc - 0.5 * bw, yc - 0.5 * bh, xc + 0.5 * bw, yc + 0.5 * bh))
                    gt_used_ap.append(False)
                    gt_used_op.append(False)
                    gts_by_cls[cid] += 1

                # Match detections descending by score across full PR sweep (conf >= 0.05) + operating threshold (conf >= conf_th)
                for dx1, dy1, dx2, dy2, sc, dcls in dets_all:
                    # 1) PR curve match for mAP@0.5
                    best_iou_ap, best_gi_ap = 0.0, -1
                    for gi, (gcid, gx1, gy1, gx2, gy2) in enumerate(gt_xyxy):
                        if gt_used_ap[gi] or gcid != dcls:
                            continue
                        ix0, iy0 = max(dx1, gx1), max(dy1, gy1)
                        ix1, iy1 = min(dx2, gx2), min(dy2, gy2)
                        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                        ua = max(1e-6, (dx2 - dx1) * (dy2 - dy1) + (gx2 - gx1) * (gy2 - gy1) - inter)
                        iou = inter / ua
                        if iou > best_iou_ap:
                            best_iou_ap, best_gi_ap = iou, gi
                    if best_gi_ap >= 0 and best_iou_ap >= 0.45:
                        gt_used_ap[best_gi_ap] = True
                        preds_by_cls[dcls].append((sc, 1))
                    else:
                        preds_by_cls[dcls].append((sc, 0))

                    # 2) Operating threshold stats (CM, P/R/F1, turbidity bins)
                    if sc >= conf_th:
                        best_iou = 0.0
                        best_gi = -1
                        for gi, (gcid, gx1, gy1, gx2, gy2) in enumerate(gt_xyxy):
                            if gt_used_op[gi]:
                                continue
                            ix0, iy0 = max(dx1, gx1), max(dy1, gy1)
                            ix1, iy1 = min(dx2, gx2), min(dy2, gy2)
                            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                            ua = max(1e-6, (dx2 - dx1) * (dy2 - dy1) + (gx2 - gx1) * (gy2 - gy1) - inter)
                            iou = inter / ua
                            if iou > best_iou:
                                best_iou = iou
                                best_gi = gi
                        if best_gi >= 0 and best_iou >= 0.45:
                            gcid = gt_xyxy[best_gi][0]
                            cm[gcid, dcls] += 1
                            if gcid == dcls:
                                gt_used_op[best_gi] = True
                                turb_stats[tbin]["tp"] += 1
                            else:
                                turb_stats[tbin]["fp"] += 1
                        else:
                            cm[nc, dcls] += 1
                            turb_stats[tbin]["fp"] += 1

                for gi, used in enumerate(gt_used_op):
                    if not used:
                        cm[gt_xyxy[gi][0], nc] += 1
                        turb_stats[tbin]["fn"] += 1

    per_class = {}
    aps = []
    tot_tp, tot_fp, tot_fn = 0, 0, 0
    for cid, cname in enumerate(DEFECT_NAMES):
        ngt = gts_by_cls[cid]
        plist = sorted(preds_by_cls[cid], key=lambda x: x[0], reverse=True)
        tps = np.array([p[1] for p in plist], dtype=np.float32)
        fps = 1.0 - tps
        op_tps = np.array([p[1] for p in plist if p[0] >= conf_th], dtype=np.float32)
        tp_c = int(op_tps.sum())
        fp_c = int((1.0 - op_tps).sum())
        fn_c = max(0, ngt - tp_c)
        tot_tp += tp_c; tot_fp += fp_c; tot_fn += fn_c
        prec = tp_c / max(1, tp_c + fp_c)
        rec = tp_c / max(1, ngt)
        f1 = 2 * prec * rec / max(1e-6, prec + rec)
        if ngt > 0 and len(tps) > 0:
            tp_cum = np.cumsum(tps)
            fp_cum = np.cumsum(fps)
            ap = compute_ap(tp_cum / ngt, tp_cum / np.maximum(1.0, tp_cum + fp_cum))
        else:
            ap = 0.0
        if ngt > 0:
            aps.append(ap)
        per_class[cname] = {
            "gt": ngt, "tp": tp_c, "fp": fp_c, "fn": fn_c,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "ap50": round(ap, 4),
        }

    overall_p = tot_tp / max(1, tot_tp + tot_fp)
    overall_r = tot_tp / max(1, tot_tp + tot_fn)
    overall_f1 = 2 * overall_p * overall_r / max(1e-6, overall_p + overall_r)
    mAP50 = float(np.mean(aps)) if aps else 0.0

    turb_out = {}
    for tb, st in turb_stats.items():
        p = st["tp"] / max(1, st["tp"] + st["fp"])
        r = st["tp"] / max(1, st["tp"] + st["fn"])
        f1 = 2 * p * r / max(1e-6, p + r)
        turb_out[tb] = {**st, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}

    return {
        "overall": {"precision": round(overall_p, 4), "recall": round(overall_r, 4), "f1": round(overall_f1, 4), "mAP50": round(mAP50, 4),
                    "tp": tot_tp, "fp": tot_fp, "fn": tot_fn},
        "per_class": per_class,
        "by_turbidity": turb_out,
        "confusion_matrix": cm.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=pathlib.Path, default=ROOT / "datasets" / "pipeline_v2")
    ap.add_argument("--extra-dataset", type=pathlib.Path, default=None, help="Optional extra imported dataset for mixed training")
    ap.add_argument("--test-dataset", type=pathlib.Path, default=None, help="Override test set directory (e.g. real_proxy)")
    ap.add_argument("--weights-init", type=pathlib.Path, default=None, help="Optional .pt checkpoint for fine-tuning (5B.4)")
    ap.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "ai")
    ap.add_argument("--onnx-out", type=pathlib.Path, default=ROOT / "ai" / "models" / "defect_detector.onnx")
    ap.add_argument("--epochs", type=int, default=26)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "ai" / "train_config.yaml").read_text(encoding="utf-8"))["defect_detector"]
    in_w, in_h = int(cfg["input_width"]), int(cfg["input_height"])
    nc = int(cfg["num_classes"])
    bs = int(cfg["batch_size"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_entries = gather_entries(args.dataset, "train.txt")
    if args.extra_dataset and args.extra_dataset.exists():
        tr_entries.extend(gather_entries(args.extra_dataset, "train.txt"))
    va_entries = gather_entries(args.dataset, "val.txt")
    te_dir = args.test_dataset if (args.test_dataset and args.test_dataset.exists()) else args.dataset
    te_entries = gather_entries(te_dir, "test.txt")

    tr_ds = DefectDataset(tr_entries, in_w, in_h, augment=True, use_visible_only=True)
    va_ds = DefectDataset(va_entries, in_w, in_h, augment=False, use_visible_only=True)
    te_ds = DefectDataset(te_entries, in_w, in_h, augment=False, use_visible_only=True)
    has_vis_filter = any(len(e) > 3 and e[3] is not None for e in te_entries[:16])
    te_all_dl = None
    if has_vis_filter:
        te_all_ds = DefectDataset(te_entries, in_w, in_h, augment=False, use_visible_only=False)
        te_all_dl = DataLoader(te_all_ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=True, collate_fn=collate_det)

    tr_dl = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=0, pin_memory=True, collate_fn=collate_det)
    va_dl = DataLoader(va_ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=True, collate_fn=collate_det)
    te_dl = DataLoader(te_ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=True, collate_fn=collate_det)

    model = TinyUnderwaterYOLO(nc, in_w, in_h).to(device)
    if args.weights_init and args.weights_init.exists():
        model.load_state_dict(torch.load(args.weights_init, map_location=device, weights_only=True))
        print(f"[DET] Initialized weights from {args.weights_init}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.onnx_out.parent.mkdir(parents=True, exist_ok=True)

    history = {"train_loss": [], "val_mAP50": []}
    best_map = -1.0
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if not args.eval_only:
        opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        for ep in range(1, args.epochs + 1):
            model.train()
            tot_l = 0.0
            for xs, bxs, _ in tr_dl:
                xs = xs.to(device, non_blocking=True).float() * (1.0 / 255.0)
                if random.random() < 0.45:
                    B_sz = xs.size(0)
                    tint = torch.empty((B_sz, 3, 1, 1), device=device).uniform_(0.78, 1.24)
                    beta = torch.empty((B_sz, 1, 1, 1), device=device).uniform_(-0.06, 0.06)
                    xs = torch.clamp(xs * tint + beta, 0.0, 1.0)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    feats = model.forward_raw(xs)
                    loss, _ = compute_loss(feats, bxs, in_w, in_h, nc, device)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
                tot_l += float(loss.item()) * xs.size(0)
            sched.step()
            avg_l = tot_l / max(1, len(tr_ds))
            history["train_loss"].append(round(avg_l, 4))

            if ep % 2 == 0 or ep == args.epochs:
                vm = evaluate_detector(model, va_dl, in_w, in_h, nc, device, conf_th=0.22)
                vm_map = vm["overall"]["mAP50"]
                history["val_mAP50"].append((ep, vm_map))
                print(f"  [EP {ep:02d}/{args.epochs}] loss={avg_l:.4f} val_mAP@0.5={vm_map:.4f} F1={vm['overall']['f1']:.4f}", flush=True)
                if vm_map >= best_map:
                    best_map = vm_map
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                print(f"  [EP {ep:02d}/{args.epochs}] loss={avg_l:.4f}", flush=True)

        model.load_state_dict(best_state)
        pt_path = args.onnx_out.with_suffix(".pt")
        torch.save(best_state, pt_path)

        model_cpu = model.cpu().eval()
        dummy = torch.randn(1, 3, in_h, in_w)
        torch.onnx.export(model_cpu, dummy, str(args.onnx_out), opset_version=14,
                          input_names=["image"], output_names=["detections"])
        model = model_cpu.to(device)

    test_metrics = evaluate_detector(model, te_dl, in_w, in_h, nc, device, conf_th=0.25)
    print(f"[DET] TEST RESULT (Optically Visible CVI) -> P={test_metrics['overall']['precision']:.4f} R={test_metrics['overall']['recall']:.4f} "
          f"F1={test_metrics['overall']['f1']:.4f} mAP@0.5={test_metrics['overall']['mAP50']:.4f}")
    test_all_metrics = None
    if te_all_dl is not None:
        test_all_metrics = evaluate_detector(model, te_all_dl, in_w, in_h, nc, device, conf_th=0.25)
        print(f"[DET] TEST RESULT (All 3D Projected 0.25-5.5m) -> P={test_all_metrics['overall']['precision']:.4f} R={test_all_metrics['overall']['recall']:.4f} "
              f"F1={test_all_metrics['overall']['f1']:.4f} mAP@0.5={test_all_metrics['overall']['mAP50']:.4f}")

    if not args.eval_only and history["train_loss"]:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
        a1.plot(history["train_loss"], color="#1f77b4", label="Train Loss")
        a1.set_title("Training Loss (RTX 4070 SUPER)"); a1.set_xlabel("Epoch"); a1.grid(True, alpha=0.3)
        if history["val_mAP50"]:
            a2.plot([x[0] for x in history["val_mAP50"]], [x[1] for x in history["val_mAP50"]], "o-", color="#d62728")
        a2.set_title("Validation mAP@0.5"); a2.set_xlabel("Epoch"); a2.grid(True, alpha=0.3)
        fig.savefig(args.out_dir / "loss_curves.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

    cm = np.array(test_metrics["confusion_matrix"], dtype=np.float32)
    labels_cm = DEFECT_NAMES + ["bg"]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(cm / np.maximum(1.0, cm.sum(axis=1, keepdims=True)), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels_cm))); ax.set_xticklabels(labels_cm, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels_cm))); ax.set_yticklabels(labels_cm, fontsize=8)
    for i in range(len(labels_cm)):
        for j in range(len(labels_cm)):
            if cm[i, j] > 0:
                ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=7, color="black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Ground Truth"); ax.set_title("Defect Detector Confusion Matrix")
    fig.savefig(args.out_dir / "confusion_matrix.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    out_json = {"best_val_mAP50": best_map, "test": test_metrics, "history": history, "onnx_path": str(args.onnx_out)}
    if test_all_metrics is not None:
        out_json["test_all_3d"] = test_all_metrics
    (args.out_dir / "defect_detector_metrics.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
