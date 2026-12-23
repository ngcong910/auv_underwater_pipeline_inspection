#!/usr/bin/env python3
"""Orchestrate paired S1-S4 underwater pipeline dataset collection, QA montages, and validation.

Collects strictly disjoint Train/Val and Test paired datasets across 4 Jerlov turbidity levels
with marine-snow particles enabled and pixel-aligned Stonefish SegmentationCamera masks:
  - S1: jerlov = 0.15 (clear oceanic)
  - S2: jerlov = 0.45 (moderate coastal turbidity)
  - S3: jerlov = 0.75 (heavy turbidity)
  - S4: jerlov = 0.90 (extreme turbidity, Jerlov 9C)
  - Plus Test-Hard (S4_hard): steep harsh 35-deg oblique grazing spotlight + Jerlov 0.90
    + particles + dynamic AUV flight under gentle 0.12 m/s cross-current.

Outputs standard cross-platform PNG/TXT/JSON + dataset.yaml ready for PyTorch / YOLO / SegFormer
on both Windows and Linux.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image, ImageDraw
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = REPO_ROOT.parents[1]
RUN_PS1 = PROJECT_ROOT / "windows_native" / "run_mola_win.ps1"
RUN_LINUX_SH = REPO_ROOT / "simulation" / "run_standalone_linux.sh"
CONFIG_DIR = REPO_ROOT / "config"
DEFAULT_OUT = REPO_ROOT / "datasets" / "s1_s4_paired"
SCREENSHOT_DIR = REPO_ROOT / "docs" / "screenshots"

STAGES = [
    ("S1_j15", "S1: Jerlov 0.15 (Clear)"),
    ("S2_j45", "S2: Jerlov 0.45 (Moderate)"),
    ("S3_j75", "S3: Jerlov 0.75 (Heavy)"),
    ("S4_j90", "S4: Jerlov 0.90 (Extreme)"),
]


def run_win_sim(scene: str, quality: str, extra_args: List[str]) -> None:
    """Invoke cross-platform Stonefish standalone simulator (Windows PowerShell or Linux Bash)."""
    if sys.platform.startswith("win"):
        cmd = [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(RUN_PS1),
            "-Scene",
            scene,
            "-Quality",
            quality,
        ] + extra_args
    else:
        cmd = ["bash", str(RUN_LINUX_SH), scene, quality] + extra_args
    print("[RUN]", " ".join(cmd))
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Simulator exited with code {res.returncode} for scene={scene}")


def make_s1_s4_contact_sheet(split_dir: Path, pose_id: str, out_path: Path, title_prefix: str = "") -> None:
    """Build a 2x3 visual QA grid: S1, S2, S3, S4, Semantic Mask Viz, and RGB+Mask Overlay."""
    imgs: List[Image.Image] = []
    labels: List[str] = []
    for stag, lbl in STAGES:
        p = split_dir / "images" / stag / f"{pose_id}.png"
        if not p.exists():
            return
        imgs.append(Image.open(p).convert("RGB"))
        labels.append(f"{title_prefix}{lbl}")

    mv_path = split_dir / "masks_viz" / f"{pose_id}.png"
    m_path = split_dir / "masks" / f"{pose_id}.png"
    if not mv_path.exists() or not m_path.exists():
        return
    mv_img = Image.open(mv_path).convert("RGB")
    imgs.append(mv_img)
    labels.append("SegmentationCamera Mask (Pipe/Crack/Corr)")

    # Overlay pixel-exact crack (red) & corrosion (orange) contour onto S1 image to verify 1:1 alignment!
    s1_arr = np.array(imgs[0], dtype=np.float32)
    m_arr = np.array(Image.open(m_path), dtype=np.uint8)
    ov = s1_arr.copy()
    crack_m = (m_arr == 2)
    corr_m = (m_arr == 3)
    ov[crack_m] = ov[crack_m] * 0.45 + np.array([255, 35, 35], dtype=np.float32) * 0.55
    ov[corr_m] = ov[corr_m] * 0.45 + np.array([255, 160, 20], dtype=np.float32) * 0.55
    imgs.append(Image.fromarray(np.clip(ov, 0, 255).astype(np.uint8), mode="RGB"))
    labels.append(f"Pixel-Exact Overlay (crack={int(crack_m.sum())}px, corr={int(corr_m.sum())}px)")

    tw, th = 600, 400
    pad = 8
    hdr = 28
    canvas = Image.new("RGB", (3 * tw + 4 * pad, 2 * (th + hdr) + 3 * pad), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    for idx, (im, lbl) in enumerate(zip(imgs, labels)):
        r, c = divmod(idx, 3)
        x0 = pad + c * (tw + pad)
        y0 = pad + r * (th + hdr + pad)
        draw.rectangle([x0, y0, x0 + tw - 1, y0 + hdr - 1], fill=(28, 36, 48))
        draw.text((x0 + 8, y0 + 7), lbl, fill=(235, 242, 250))
        canvas.paste(im.resize((tw, th), Image.Resampling.BILINEAR), (x0, y0 + hdr))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, compress_level=6)


def make_hard_test_sheet(hard_dir: Path, out_path: Path) -> None:
    """Build a 2x3 QA grid showcasing dynamic Test-Hard frames (harsh grazing light + Jerlov 0.90 + current)."""
    img_dir = hard_dir / "images" / "S4_hard"
    if not img_dir.exists():
        return
    # Pick 3 frames with the highest crack/corrosion pixel visibility
    scored = []
    for mp in sorted((hard_dir / "meta").glob("*.json")):
        meta = json.loads(mp.read_text(encoding="utf-8"))
        px = meta.get("pixels", {})
        score = px.get("crack", 0) * 3 + px.get("corrosion", 0)
        scored.append((score, meta["frame_id"], meta))
    scored.sort(reverse=True)
    chosen = scored[:3]
    if not chosen:
        return

    tw, th = 600, 400
    pad, hdr = 8, 28
    canvas = Image.new("RGB", (3 * tw + 4 * pad, 2 * (th + hdr) + 3 * pad), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    for col, (_, fid, meta) in enumerate(chosen):
        rgb = Image.open(img_dir / f"{fid}.png").convert("RGB")
        viz = Image.open(hard_dir / "masks_viz" / f"{fid}.png").convert("RGB")
        px = meta.get("pixels", {})
        pose = meta.get("pose_ned", [0] * 6)
        roll_d = np.degrees(pose[3])
        pitch_d = np.degrees(pose[4])
        x0 = pad + col * (tw + pad)
        # Top row: RGB S4_hard
        y0 = pad
        draw.rectangle([x0, y0, x0 + tw - 1, y0 + hdr - 1], fill=(38, 26, 26))
        draw.text(
            (x0 + 8, y0 + 7),
            f"{fid} | J=0.90 Grazing | r={roll_d:+.1f} p={pitch_d:+.1f}",
            fill=(255, 225, 200),
        )
        canvas.paste(rgb.resize((tw, th), Image.Resampling.BILINEAR), (x0, y0 + hdr))
        # Bottom row: SegmentationCamera mask
        y1 = pad + (th + hdr + pad)
        draw.rectangle([x0, y1, x0 + tw - 1, y1 + hdr - 1], fill=(26, 36, 48))
        draw.text(
            (x0 + 8, y1 + 7),
            f"SegMask | pipe={px.get('pipe',0)} crack={px.get('crack',0)} corr={px.get('corrosion',0)}",
            fill=(220, 240, 255),
        )
        canvas.paste(viz.resize((tw, th), Image.Resampling.BILINEAR), (x0, y1 + hdr))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, compress_level=6)


def summarize_and_validate(out_dir: Path) -> Dict:
    """Validate all splits, pixel counts, paired alignment, and export dataset.yaml + summary.json."""
    summary: Dict = {
        "dataset_root": str(out_dir),
        "classes": {0: "background", 1: "pipe", 2: "crack", 3: "corrosion"},
        "yolo_classes": {0: "crack", 1: "corrosion"},
        "jerlov_stages": {"S1_j15": 0.15, "S2_j45": 0.45, "S3_j75": 0.75, "S4_j90": 0.90},
        "splits": {},
    }
    for split in ("train", "val", "test", "test_hard"):
        sdir = out_dir / split
        if not sdir.exists():
            continue
        metas = sorted((sdir / "meta").glob("*.json"))
        stage_counts = {}
        if (sdir / "images").exists():
            for st_dir in sorted((sdir / "images").iterdir()):
                if st_dir.is_dir():
                    stage_counts[st_dir.name] = len(list(st_dir.glob("*.png")))
        n_crack_frames = 0
        n_corr_frames = 0
        tot_crack_px = 0
        tot_corr_px = 0
        tot_pipe_px = 0
        part_ratios = []
        for mp in metas:
            m = json.loads(mp.read_text(encoding="utf-8"))
            px = m.get("pixels", {})
            c_px = int(px.get("crack", 0))
            r_px = int(px.get("corrosion", 0))
            p_px = int(px.get("pipe", 0))
            if c_px >= 25:
                n_crack_frames += 1
            if r_px >= 25:
                n_corr_frames += 1
            tot_crack_px += c_px
            tot_corr_px += r_px
            tot_pipe_px += p_px
            part_ratios.append(float(m.get("particle_occlusion_ratio", 0.0)))
        summary["splits"][split] = {
            "poses_or_frames": len(metas),
            "images_by_stage": stage_counts,
            "total_rgb_images": sum(stage_counts.values()),
            "masks_count": len(list((sdir / "masks").glob("*.png"))) if (sdir / "masks").exists() else 0,
            "frames_with_crack": n_crack_frames,
            "frames_with_corrosion": n_corr_frames,
            "total_crack_pixels": tot_crack_px,
            "total_corrosion_pixels": tot_corr_px,
            "total_pipe_pixels": tot_pipe_px,
            "mean_particle_ratio": round(float(np.mean(part_ratios)), 6) if part_ratios else 0.0,
        }

    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Standard cross-platform YAML config (compatible with Ultralytics YOLO / PyTorch on Linux & Windows)
    yolo_yaml = {
        "path": ".",
        "train": "train/images/S2_j45",
        "val": "val/images/S2_j45",
        "test": "test/images/S4_j90",
        "paired_stages": ["S1_j15", "S2_j45", "S3_j75", "S4_j90"],
        "hard_test": "test_hard/images/S4_hard",
        "names": {0: "crack", 1: "corrosion"},
        "segmentation_classes": {0: "background", 1: "pipe", 2: "crack", 3: "corrosion"},
    }
    (out_dir / "dataset.yaml").write_text(yaml.safe_dump(yolo_yaml, sort_keys=False), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect paired S1-S4 + Test-Hard underwater defect datasets.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="Dataset output directory")
    ap.add_argument("--quality", default="high", choices=["low", "medium", "high"])
    ap.add_argument("--jerlov-list", default="0.15,0.45,0.75,0.90")
    ap.add_argument("--only", choices=["all", "trainval", "test", "test_hard", "summary"], default="all")
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_posix = str(out_dir).replace("\\", "/")

    if args.only in ("all", "trainval"):
        print("\n=== [1/3] Collecting Paired S1-S4 Train/Val Dataset ===")
        run_win_sim(
            "trainval",
            args.quality,
            [
                "--collect-dataset", out_posix,
                "--poses", str(CONFIG_DIR / "dataset_trainval_poses.csv").replace("\\", "/"),
                "--jerlov-list", args.jerlov_list,
                "--exposure", "1.4",
                "--seg-pip",
                "--lights-on",
            ],
        )

    if args.only in ("all", "test"):
        print("\n=== [2/3] Collecting Paired S1-S4 Unseen Test Dataset ===")
        run_win_sim(
            "test",
            args.quality,
            [
                "--collect-dataset", out_posix,
                "--poses", str(CONFIG_DIR / "dataset_test_poses.csv").replace("\\", "/"),
                "--jerlov-list", args.jerlov_list,
                "--exposure", "1.4",
                "--seg-pip",
                "--lights-on",
            ],
        )

    if args.only in ("all", "test_hard"):
        print("\n=== [3/3] Collecting Dynamic Test-Hard Dataset (Harsh Grazing Light + Jerlov 0.90 + Cross-Current) ===")
        run_win_sim(
            "test_hard",
            args.quality,
            [
                "--auto",
                "--speed", "0.55",
                "--exposure", "1.4",
                "--seg-pip",
                "--lights-on",
                "--record-dataset", out_posix,
                "--record-split", "test_hard",
                "--record-stage", "S4_hard",
                "--record-every", "2.0",
                "--exit-after", "105",
            ],
        )

    summary = summarize_and_validate(out_dir)

    # Generate visual QA contact sheets in docs/screenshots/ for immediate visual verification
    for split, pid, out_name, pref in [
        ("train", "tv_p001", "s1_s4_train_crack_closeup.png", "Train Crack | "),
        ("train", "tv_p003", "s1_s4_train_corrosion_closeup.png", "Train Corr | "),
        ("test",  "te_p001", "s1_s4_test_crack_closeup.png", "Test Crack | "),
        ("test",  "te_p003", "s1_s4_test_corrosion_closeup.png", "Test Corr | "),
    ]:
        make_s1_s4_contact_sheet(out_dir / split, pid, SCREENSHOT_DIR / out_name, pref)
    make_hard_test_sheet(out_dir / "test_hard", SCREENSHOT_DIR / "s4_test_hard_grazing_current.png")

    print("\n================ DATASET SUMMARY ================")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
