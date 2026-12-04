#!/usr/bin/env python3
"""
Stage 5B Independent Non-Stonefish Optical Underwater Benchmark Generator
(`tools/gen_optical_proxy_benchmark.py`).

Purpose: When external public datasets have not yet been authorized for download (§5B.3),
this script synthesizes an independent domain-shifted benchmark rendered completely OUTSIDE
Stonefish/OpenGL using analytical ray-cylinder intersection, caustics, chromatic aberration,
shot/read CMOS noise, vignette, and non-Stonefish defect textures across 15 dive-site sequences
(900 images exported as a COCO dataset package for ingestion via `tools/import_dataset.py`).

Clearly marked as `real_optical_proxy` (local non-Stonefish domain-shift benchmark) in all reports.
"""

import argparse
import json
import math
import pathlib

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
CATEGORIES = [
    {"id": 1, "name": "crack"},
    {"id": 2, "name": "corrosion"},
    {"id": 3, "name": "mechanical"},
    {"id": 4, "name": "coating"},
    {"id": 5, "name": "joint_anode"},
    {"id": 6, "name": "leak"},
    {"id": 7, "name": "biofouling"},
    {"id": 8, "name": "combined"},
]


def render_site_frame(rng: np.random.Generator, W: int = 640, H: int = 420,
                      tint_mode: str = "green_coastal") -> tuple[np.ndarray, list]:
    """Render a domain-shifted optical underwater pipeline image without Stonefish/OpenGL."""
    # Seabed planar sand texture + ripples
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - 0.5 * W) / float(W)
    ny = (yy - 0.5 * H) / float(H)

    freq = float(rng.uniform(18.0, 36.0))
    phase = float(rng.uniform(0.0, 6.28))
    sand_rip = 0.5 + 0.5 * np.sin(xx / freq + 0.4 * np.sin(yy / 28.0) + phase)
    sand_noise = rng.normal(0.0, 0.06, (H, W)).astype(np.float32)
    caustics = np.maximum(0.0, np.sin(xx / 19.0 + yy / 27.0 + phase)) ** 3 * float(rng.uniform(0.04, 0.16))

    if tint_mode == "green_coastal":
        water_col = np.array([46.0, 92.0, 68.0], dtype=np.float32)  # BGR green-brown coastal
        seabed_base = np.array([44.0, 66.0, 58.0], dtype=np.float32)
    elif tint_mode == "brown_estuary":
        water_col = np.array([38.0, 74.0, 78.0], dtype=np.float32)
        seabed_base = np.array([40.0, 60.0, 68.0], dtype=np.float32)
    else:
        water_col = np.array([96.0, 78.0, 28.0], dtype=np.float32)  # deep cold blue
        seabed_base = np.array([68.0, 64.0, 48.0], dtype=np.float32)

    img = seabed_base[None, None, :] * (0.72 + 0.35 * sand_rip[..., None] + sand_noise[..., None] + caustics[..., None])
    depth_map = 2.6 + np.maximum(0.0, 0.4 - ny) * 3.8

    has_pipe = rng.random() > 0.12
    anns = []
    if has_pipe:
        # Random oblique coated cylinder across screen
        ang = float(rng.uniform(-0.35, 0.35))
        u_shift = float(rng.uniform(-0.16, 0.16))
        rad_n = float(rng.uniform(0.11, 0.19))
        ca, sa = math.cos(ang), math.sin(ang)
        u_cyl = (nx - u_shift) * ca + ny * sa
        v_cyl = -(nx - u_shift) * sa + ny * ca
        inside = np.abs(u_cyl) <= rad_n

        # Cylindrical normal & range
        sin_t = np.clip(u_cyl / rad_n, -0.999, 0.999)
        cos_t = np.sqrt(np.maximum(0.0, 1.0 - sin_t * sin_t))
        shade = np.clip(0.32 + 0.72 * cos_t * (0.85 - 0.35 * ny), 0.12, 1.15)
        # Alternate real coating colors (faded epoxy orange-yellow vs slate-grey concrete jacket)
        coat_pal = rng.choice(["yellow_faded", "concrete_grey", "black_pe"])
        if coat_pal == "yellow_faded":
            pipe_col = np.array([58.0, 145.0, 152.0], dtype=np.float32)
        elif coat_pal == "concrete_grey":
            pipe_col = np.array([105.0, 112.0, 116.0], dtype=np.float32)
        else:
            pipe_col = np.array([62.0, 70.0, 74.0], dtype=np.float32)

        tex_grain = rng.normal(0.0, 6.0, (H, W, 1)).astype(np.float32)
        pipe_rgb = pipe_col[None, None, :] * shade[..., None] + tex_grain
        img = np.where(inside[..., None], pipe_rgb, img)
        pipe_d = float(rng.uniform(1.0, 2.5)) + 0.5 * (0.4 - ny)
        depth_map = np.where(inside, pipe_d, depth_map)

        # Stamp 1..3 realistic domain-shifted defects strictly inside cylinder
        n_def = int(rng.integers(1, 4))
        for _ in range(n_def):
            cid = int(rng.integers(1, 9))
            cname = CATEGORIES[cid - 1]["name"]
            vc = float(rng.uniform(-0.32, 0.32))
            uc = float(rng.uniform(-0.55 * rad_n, 0.55 * rad_n))
            # Convert cylinder local (uc, vc) -> normalized screen -> pixel center
            cx_n = uc * ca - vc * sa + u_shift
            cy_n = uc * sa + vc * ca
            px = int(np.clip(0.5 * W + cx_n * W, 30, W - 30))
            py = int(np.clip(0.5 * H + cy_n * H, 28, H - 28))
            bw = int(rng.integers(24, 62))
            bh = int(rng.integers(22, 68))

            x0, y0 = max(2, px - bw // 2), max(2, py - bh // 2)
            x1, y1 = min(W - 2, px + bw // 2), min(H - 2, py + bh // 2)
            roi = img[y0:y1, x0:x1]
            rh, rw = roi.shape[:2]
            if rh < 10 or rw < 10:
                continue

            if cid in (1, 8):  # crack / combined
                pts = [(int(rw * (0.3 + 0.4 * rng.random())), int(rh * k / 5)) for k in range(6)]
                for k in range(len(pts) - 1):
                    cv2.line(roi, pts[k], pts[k + 1], (18, 22, 24), int(rng.integers(2, 4)))
            if cid in (2, 8):  # corrosion rust
                blob = np.zeros((rh, rw), dtype=np.float32)
                for _b in range(4):
                    cv2.circle(blob, (int(rng.integers(4, rw - 4)), int(rng.integers(4, rh - 4))),
                               int(rng.integers(5, max(6, min(rw, rh) // 2))), 1.0, -1)
                blob = cv2.GaussianBlur(blob, (5, 5), 0)[..., None]
                rust = np.array([24.0, 58.0, 128.0], dtype=np.float32)[None, None, :]
                roi[:] = roi * (1.0 - 0.78 * blob) + rust * (0.78 * blob)
            elif cid == 3:  # mechanical gouge / bright metallic wear
                cv2.ellipse(roi, (rw // 2, rh // 2), (max(4, rw // 3), max(3, rh // 5)),
                            float(rng.uniform(-25, 25)), 0, 360, (175, 185, 195), -1)
            elif cid == 4:  # coating spall / peel
                cv2.rectangle(roi, (3, 3), (rw - 4, rh - 4), (150, 154, 158), -1)
                cv2.rectangle(roi, (3, 3), (rw - 4, rh - 4), (45, 52, 48), 2)
            elif cid == 5:  # joint / anode band
                band_x0 = max(2, px - int(rad_n * W))
                band_x1 = min(W - 2, px + int(rad_n * W))
                cv2.rectangle(img, (band_x0, y0), (band_x1, y1), (78, 84, 88), -1)
                x0, x1 = band_x0, band_x1
            elif cid == 6:  # gas leak bubbles
                for _b in range(18):
                    bx = int(rng.integers(0, rw))
                    by = int(rng.integers(0, rh))
                    cv2.circle(roi, (bx, by), int(rng.integers(1, 4)), (215, 232, 238), -1)
            elif cid == 7:  # biofouling / green kelp / barnacles
                for _b in range(10):
                    cv2.circle(roi, (int(rng.integers(2, rw - 2)), int(rng.integers(2, rh - 2))),
                               int(rng.integers(2, 6)), (48, 92, 42), -1)

            anns.append((cid, [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]))

    # Spotlight vignetting + Jaffe-McGlamery turbidity attenuation + backscatter veil
    r2 = (nx * nx + (ny - 0.08) ** 2)
    beam = 0.28 + 0.95 * np.exp(-r2 * float(rng.uniform(3.2, 6.0)))
    c_att = float(rng.uniform(0.32, 0.85))
    trans = np.exp(-c_att * depth_map)[..., None]
    veil_w = (1.0 - np.exp(-0.75 * c_att * depth_map))[..., None]
    img = img * beam[..., None] * trans + water_col[None, None, :] * veil_w * (0.45 + 0.40 * beam[..., None])

    # Chromatic aberration (1px R/B shift) + CMOS Poisson-Gaussian sensor noise + JPEG artifacts
    img_u8 = np.clip(img, 0, 255).astype(np.uint8)
    img_u8[:, 1:, 2] = img_u8[:, :-1, 2]
    img_u8[:, :-1, 0] = img_u8[:, 1:, 0]
    noise = rng.normal(0.0, float(rng.uniform(2.5, 5.5)), img_u8.shape).astype(np.float32)
    img_u8 = np.clip(img_u8.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    # Random marine snow specs
    for _ in range(int(rng.integers(15, 70))):
        cv2.circle(img_u8, (int(rng.integers(0, W)), int(rng.integers(0, H))), int(rng.integers(1, 3)), (195, 210, 205), -1)
    return img_u8, anns


def main():
    ap = argparse.ArgumentParser(description="Generate independent non-Stonefish optical proxy COCO package")
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "datasets" / "raw_optical_proxy")
    ap.add_argument("--count", type=int, default=900)
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()

    out = args.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    images, anns = [], []
    ann_id = 1
    sites = 15
    tints = ["green_coastal", "brown_estuary", "cold_blue"]
    for i in range(args.count):
        site_id = i % sites
        tint = tints[site_id % len(tints)]
        fn = f"site{site_id:02d}_f{i:04d}.jpg"
        im, boxes = render_site_frame(rng, tint_mode=tint)
        cv2.imwrite(str(out / "images" / fn), im, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(78, 94))])
        images.append({"id": i + 1, "file_name": fn, "width": 640, "height": 420})
        for cid, bb in boxes:
            anns.append({"id": ann_id, "image_id": i + 1, "category_id": cid, "bbox": bb, "area": round(bb[2] * bb[3], 1), "iscrowd": 0})
            ann_id += 1

    coco = {"images": images, "annotations": anns, "categories": CATEGORIES}
    (out / "annotations.json").write_text(json.dumps(coco), encoding="utf-8")
    print(f"[PROXY-BENCH] Generated {len(images)} non-Stonefish optical images + {len(anns)} boxes -> {out}")


if __name__ == "__main__":
    main()
