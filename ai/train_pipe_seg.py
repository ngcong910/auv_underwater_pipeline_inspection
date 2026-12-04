#!/usr/bin/env python3
"""
Stage 5C.5 & 5.1: Lightweight Pipe Segmentation Network (`ai/train_pipe_seg.py`).
Trained from scratch on RTX 4070 SUPER using CUDA AMP on `datasets/pipeline_v2`.
Exports `ai/models/pipe_seg.onnx` ([1,3,256,384] -> [1,1,256,384]) and reports Test Pipe IoU.
"""

import argparse
import concurrent.futures
import hashlib
import json
import pathlib
import random

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]


class DSBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_in, 3, padding=1, groups=c_in, bias=False),
            nn.BatchNorm2d(c_in),
            nn.ReLU6(inplace=True),
            nn.Conv2d(c_in, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU6(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class TinyPipeUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1 = nn.Sequential(nn.Conv2d(3, 24, 3, padding=1, bias=False), nn.BatchNorm2d(24), nn.ReLU6(inplace=True), DSBlock(24, 24))
        self.e2 = nn.Sequential(nn.MaxPool2d(2), DSBlock(24, 48), DSBlock(48, 48))
        self.e3 = nn.Sequential(nn.MaxPool2d(2), DSBlock(48, 96), DSBlock(96, 96))
        self.e4 = nn.Sequential(nn.MaxPool2d(2), DSBlock(96, 160), DSBlock(160, 160))
        self.up3 = DSBlock(160 + 96, 96)
        self.up2 = DSBlock(96 + 48, 48)
        self.up1 = DSBlock(48 + 24, 24)
        self.head = nn.Conv2d(24, 1, 1)

    def forward(self, x):
        x1 = self.e1(x)
        x2 = self.e2(x1)
        x3 = self.e3(x2)
        x4 = self.e4(x3)
        d3 = self.up3(torch.cat([F.interpolate(x4, size=x3.shape[2:], mode="bilinear", align_corners=False), x3], dim=1))
        d2 = self.up2(torch.cat([F.interpolate(d3, size=x2.shape[2:], mode="bilinear", align_corners=False), x2], dim=1))
        d1 = self.up1(torch.cat([F.interpolate(d2, size=x1.shape[2:], mode="bilinear", align_corners=False), x1], dim=1))
        return self.head(d1)


class PipeSegDataset(Dataset):
    def __init__(self, ds_dir: pathlib.Path, split: str, lut_net: np.ndarray, lut_gal: np.ndarray, w: int, h: int, augment: bool):
        self.ds_dir = ds_dir
        self.w = w
        self.h = h
        self.augment = augment
        lines = [l.strip() for l in (ds_dir / f"{split}.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
        self.stems = [pathlib.Path(l).stem for l in lines]

        c_root = pathlib.Path("E:/mola_datasets/v2_cache") if pathlib.Path("E:/mola_datasets").exists() else (ds_dir / ".cache")
        c_root.mkdir(parents=True, exist_ok=True)
        dhash = hashlib.md5(f"{ds_dir.resolve()}_{split}_{len(self.stems)}_{w}x{h}".encode()).hexdigest()[:10]
        img_npy = c_root / f"seg_{split}_{dhash}_imgs.npy"
        msk_npy = c_root / f"seg_{split}_{dhash}_msks.npy"
        if not (img_npy.exists() and msk_npy.exists()):
            print(f"[PIPE-SEG] Caching {len(self.stems)} {split} resized frames ({w}x{h}) -> {img_npy.name}...", flush=True)
            imgs_mm = np.lib.format.open_memmap(str(img_npy), mode="w+", dtype=np.uint8, shape=(len(self.stems), h, w, 3))
            msks_mm = np.lib.format.open_memmap(str(msk_npy), mode="w+", dtype=np.uint8, shape=(len(self.stems), h, w))

            def _load_one(item):
                idx_i, st_i = item
                im = cv2.imread(str(ds_dir / "images" / f"{st_i}.png"))
                seg = cv2.imread(str(ds_dir / "seg" / f"{st_i}.png"), cv2.IMREAD_UNCHANGED)
                if im is None:
                    im_r = np.zeros((h, w, 3), dtype=np.uint8)
                else:
                    im_r = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
                if seg is None:
                    mask = np.zeros((h, w), dtype=np.uint8)
                else:
                    seg_r = cv2.resize(seg, (w, h), interpolation=cv2.INTER_NEAREST)
                    lut = lut_gal if st_i.startswith("gal_") else lut_net
                    mask = lut[np.clip(seg_r, 0, len(lut) - 1)].astype(np.uint8)
                imgs_mm[idx_i] = im_r
                msks_mm[idx_i] = mask

            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
                list(ex.map(_load_one, enumerate(self.stems)))
            imgs_mm.flush()
            msks_mm.flush()
            del imgs_mm, msks_mm

        self.imgs = np.load(str(img_npy), mmap_mode="r")
        self.msks = np.load(str(msk_npy), mmap_mode="r")

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, idx):
        im_r = np.array(self.imgs[idx], copy=True)
        mask = np.array(self.msks[idx], dtype=np.float32)

        if self.augment and random.random() < 0.5:
            im_r = np.ascontiguousarray(im_r[:, ::-1, :])
            mask = np.ascontiguousarray(mask[:, ::-1])
        if self.augment and random.random() < 0.35:
            alpha = random.uniform(0.80, 1.22)
            beta = random.uniform(-12.0, 12.0)
            im_r = np.clip(im_r.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        x = torch.from_numpy(im_r).permute(2, 0, 1).float() / 255.0
        y = torch.from_numpy(mask[None, ...]).float()
        return x, y


def load_one_lut(map_p: pathlib.Path) -> np.ndarray:
    lut = np.zeros(65536, dtype=np.uint8)
    if not map_p.exists():
        return lut
    m = json.loads(map_p.read_text(encoding="utf-8"))
    for obj in m.get("objects", []):
        if int(obj.get("class_id", 0)) in (1, 2, 3, 4):  # pipe + baked defect entities on pipe
            lut[int(obj["seg_id"])] = 1
    return lut


def build_pipe_luts(ds_dir: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    lut_net = load_one_lut(ds_dir / "object_id_map_network.json")
    lut_gal = load_one_lut(ds_dir / "object_id_map_gallery.json")
    if lut_net.sum() == 0 and (ds_dir / "object_id_map.json").exists():
        lut_net = load_one_lut(ds_dir / "object_id_map.json")
    if lut_gal.sum() == 0:
        lut_gal = lut_net
    return lut_net, lut_gal


def evaluate_iou(model, loader, device) -> dict:
    model.eval()
    inter = 0
    union = 0
    tp_pos = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            pred = (torch.sigmoid(logits) > 0.5)
            gt = (y > 0.5)
            inter += int((pred & gt).sum().item())
            union += int((pred | gt).sum().item())
            tp_pos += int(gt.sum().item())
    iou = inter / max(1, union)
    dice = (2.0 * inter) / max(1, inter + union)
    return {"pipe_iou": round(iou, 4), "pipe_dice": round(dice, 4), "gt_fg_pixels": tp_pos}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=pathlib.Path, default=ROOT / "datasets" / "pipeline_v2")
    ap.add_argument("--config", type=pathlib.Path, default=ROOT / "ai" / "train_config.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))["pipe_segmentation"]
    W, H = int(cfg["input_width"]), int(cfg["input_height"])
    epochs = args.epochs or int(cfg["epochs"])
    bs = int(cfg["batch_size"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PIPE-SEG] Device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) epochs={epochs}")

    lut_net, lut_gal = build_pipe_luts(args.dataset)
    tr_ds = PipeSegDataset(args.dataset, "train", lut_net, lut_gal, W, H, augment=True)
    va_ds = PipeSegDataset(args.dataset, "val", lut_net, lut_gal, W, H, augment=False)
    te_ds = PipeSegDataset(args.dataset, "test", lut_net, lut_gal, W, H, augment=False)

    tr_dl = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=0, pin_memory=True)
    va_dl = DataLoader(va_ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=True)
    te_dl = DataLoader(te_ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=True)

    model = TinyPipeUNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    bce = nn.BCEWithLogitsLoss()

    history = {"train_loss": [], "val_iou": []}
    best_iou = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for x, y in tr_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                loss_b = bce(logits, y)
                probs = torch.sigmoid(logits)
                inter = (probs * y).sum(dim=(2, 3))
                union = (probs + y).sum(dim=(2, 3)) + 1e-5
                loss_d = 1.0 - ((2.0 * inter + 1e-5) / union).mean()
                loss = 0.5 * loss_b + 0.5 * loss_d
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += float(loss.item()) * x.size(0)
        sched.step()
        tr_l = tot_loss / max(1, len(tr_ds))
        val_m = evaluate_iou(model, va_dl, device)
        history["train_loss"].append(round(tr_l, 4))
        history["val_iou"].append(val_m["pipe_iou"])
        print(f"  [EP {ep:02d}/{epochs}] loss={tr_l:.4f} val_pipe_IoU={val_m['pipe_iou']:.4f}", flush=True)
        if val_m["pipe_iou"] > best_iou:
            best_iou = val_m["pipe_iou"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)
    test_m = evaluate_iou(model, te_dl, device)
    print(f"[PIPE-SEG] TEST IoU = {test_m['pipe_iou']:.4f} | TEST Dice = {test_m['pipe_dice']:.4f}")

    # Export ONNX model (probabilities output in [0,1])
    class ExportWrapper(nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, x): return torch.sigmoid(self.m(x))

    onnx_out = ROOT / cfg["onnx_path"]
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    ew = ExportWrapper(model).cpu().eval()
    dummy = torch.randn(1, 3, H, W)
    torch.onnx.export(ew, dummy, str(onnx_out), opset_version=14, input_names=["image"], output_names=["pipe_prob"])
    torch.save(best_state, ROOT / "ai" / "models" / "pipe_seg.pt")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["train_loss"], label="Train Loss")
    ax.plot(history["val_iou"], label="Val Pipe IoU")
    ax.set_xlabel("Epoch"); ax.set_title("Pipe Segmentation Training (RTX 4070 SUPER)"); ax.legend(); ax.grid(True, alpha=0.3)
    fig.savefig(ROOT / "ai" / "pipe_seg_loss_curve.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    res = {"best_val_iou": best_iou, "test": test_m, "history": history, "onnx_path": str(onnx_out)}
    (ROOT / "ai" / "pipe_seg_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
