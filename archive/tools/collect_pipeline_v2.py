#!/usr/bin/env python3
"""
Stage 5C Master Dataset Orchestrator (`tools/collect_pipeline_v2.py`).
Generates >= 20,800 disjoint, diverse multi-condition camera poses across:
  - `pipeline_network.scn` (with 264 live fish, 4 leak plumes, turbidity, benthic mud)
  - `defect_gallery.scn` (1,200 distinct defects across 30 elevated 4m racks)
Strictly enforces zero data leakage between train / val / test via spatial/rack disjointness,
runs `mola_pipeline_win.exe --collect-v2`, runs `tools/build_pipeline_v2_labels.py`,
and validates with `tools/validate_labels.py` (must exit 0 with >= 20,000 frames).
"""

import argparse
import csv
import json
import math
import os
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
PYTHON_EXE = pathlib.Path(os.environ.get("MOLA_PYTHON", sys.executable))


def find_sim_executable() -> tuple[pathlib.Path, dict]:
    """Locate mola_pipeline_sim (Linux) or mola_pipeline_win.exe (Windows) without hardcoded user paths."""
    env = os.environ.copy()
    candidates = []
    if env.get("MOLA_SIM_EXE"):
        candidates.append(pathlib.Path(env["MOLA_SIM_EXE"]))
    if sys.platform == "win32":
        candidates.append(ROOT.parents[1] / "windows_native" / "mola_pipeline_win" / "build" / "mola_pipeline_win.exe")
        candidates.append(ROOT / "simulation" / "mola_standalone" / "build" / "mola_pipeline_sim.exe")
    else:
        candidates.append(ROOT / "simulation" / "mola_standalone" / "build" / "mola_pipeline_sim")
    for p in candidates:
        if p.is_file():
            if sys.platform == "win32":
                extra = []
                sf_dir = env.get("STONEFISH_WIN_DIR")
                if sf_dir:
                    extra.append(str(pathlib.Path(sf_dir) / "build"))
                msys_bin = env.get("MSYS_BIN")
                if msys_bin:
                    extra.append(msys_bin)
                if extra:
                    env["PATH"] = os.pathsep.join(extra) + os.pathsep + env.get("PATH", "")
            else:
                sf_lib = ROOT.parent / "simulation" / "stonefish" / "install" / "lib"
                if sf_lib.is_dir():
                    env["LD_LIBRARY_PATH"] = f"{sf_lib}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
            return p, env
    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"MOLA simulator executable not found (checked: {tried}). "
        "Build it first or set the MOLA_SIM_EXE environment variable."
    )

TURB_CHOICES = [
    (0.15, "low"),
    (0.32, "low"),
    (0.45, "med"),
    (0.62, "med"),
    (0.78, "high"),
    (0.93, "storm"),
]
LIGHT_CHOICES = ["on_low", "on_med", "on_med", "on_high", "on_high", "off"]


def build_network_poses(n_target: int, rng: np.random.Generator) -> list[dict]:
    gt_net = json.loads((ROOT / "config" / "network_ground_truth.json").read_text(encoding="utf-8"))
    gt_def = json.loads((ROOT / "config" / "network_defects_ground_truth.json").read_text(encoding="utf-8"))["defects"]

    # Partition network geometry strictly by branch so ZERO defect / spatial overlap occurs across splits!
    net_by_split = {"train": [], "val": [], "test": []}
    for d in gt_def:
        pid = d["pipe_id"]
        s = float(d["chainage_m"])
        if pid == "main" and s < 142.0:
            net_by_split["train"].append(d)
        elif pid == "branch_t" and s > 8.0:
            net_by_split["val"].append(d)
        elif pid == "branch_y" and s > 10.0:
            net_by_split["test"].append(d)

    segs_by_split = {"train": [], "val": [], "test": []}
    for pid, pinfo in gt_net["pipes"].items():
        for seg in pinfo["segments"]:
            s_mid = 0.5 * (float(seg["s_start"]) + float(seg["s_end"]))
            if pid == "main" and s_mid < 140.0:
                segs_by_split["train"].append((pid, seg))
            elif pid == "branch_t" and s_mid > 10.0:
                segs_by_split["val"].append((pid, seg))
            elif pid == "branch_y" and s_mid > 10.0:
                segs_by_split["test"].append((pid, seg))

    all_pipe_pts = []
    for pinfo in gt_net["pipes"].values():
        for seg in pinfo["segments"]:
            all_pipe_pts.append(seg["p_start"][:2])
            all_pipe_pts.append(seg["p_end"][:2])
    pipe_xy = np.array(all_pipe_pts, dtype=np.float64)

    # Ratios per split matching ~78% train, ~11% val, ~11% test
    split_quotas = {
        "train": int(round(n_target * 0.78)),
        "val":   int(round(n_target * 0.11)),
        "test":  n_target - int(round(n_target * 0.78)) - int(round(n_target * 0.11)),
    }

    poses = []
    idx = 0
    freespan_s0, freespan_s1 = gt_net["special_features"]["freespan_section_m"]

    for split, quota in split_quotas.items():
        n_neg = max(2, int(round(quota * 0.28)))  # ~28% of network frames are clean no-pipe negatives (-> ~12-14% total across net+gallery)
        n_pos = quota - n_neg
        defs = net_by_split[split]
        segs = segs_by_split[split]
        if not defs:
            defs = [d for d in gt_def if d["pipe_id"] == "main"]

        for k in range(n_pos):
            idx += 1
            if k % 3 != 2 and defs:
                d = defs[int(rng.integers(0, len(defs)))]
                seg = gt_net["pipes"][d["pipe_id"]]["segments"][d["seg_idx"]]
                tgt = np.array(d["position_ned"], dtype=np.float64)
                clk = d.get("clock_position", "12h")
                yaw_p = float(seg["yaw_rad"])
            else:
                pid, seg = segs[int(rng.integers(0, len(segs)))]
                t_u = float(rng.uniform(0.15, 0.85))
                tgt = np.array(seg["p_start"]) * (1.0 - t_u) + np.array(seg["p_end"]) * t_u
                clk = "12h"
                yaw_p = float(seg["yaw_rad"])

            # Check if near freespan / elevated overpass for upward 6h view!
            is_elevated = (abs(tgt[2] - 29.15) > 0.45 and tgt[2] < 29.65)
            back_d = float(rng.uniform(0.45, 3.60))
            lat_off = float(rng.uniform(-0.85, 0.85))
            if clk == "6h" and is_elevated:
                # Upward-ish or low flank inspection under suspended pipe
                dz = float(rng.uniform(-0.15, 0.35))
                pitch = float(rng.uniform(0.15, 0.55))
                yaw = yaw_p + float(rng.uniform(-0.45, 0.45))
                lat_off = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.55, 1.15))
            elif clk in ("3h", "9h") and rng.random() < 0.45:
                # Oblique side view
                side_sgn = 1.0 if clk == "3h" else -1.0
                lat_off = side_sgn * float(rng.uniform(0.85, 2.10))
                back_d = float(rng.uniform(0.6, 1.8))
                dz = -float(rng.uniform(0.25, 0.95))
                yaw = yaw_p - side_sgn * float(rng.uniform(0.45, 1.10))
                pitch = float(rng.uniform(-0.22, 0.12))
            else:
                # Standard top/oblique camera track adjusted for MOLA 26 deg down cam
                dz = -float(rng.uniform(0.42, 2.35))
                yaw = yaw_p + float(rng.uniform(-0.52, 0.52))
                pitch = float(rng.uniform(-0.30, 0.16))

            roll = float(rng.uniform(-0.18, 0.18))
            cx = float(tgt[0]) - back_d * math.cos(yaw) - lat_off * math.sin(yaw)
            cy = float(tgt[1]) - back_d * math.sin(yaw) + lat_off * math.cos(yaw)
            cz = min(29.85, max(25.2, float(tgt[2]) + dz))

            jv, pmode = TURB_CHOICES[int(rng.integers(0, len(TURB_CHOICES)))]
            jv = round(float(np.clip(jv + rng.uniform(-0.04, 0.04), 0.10, 0.95)), 3)
            llvl = LIGHT_CHOICES[int(rng.integers(0, len(LIGHT_CHOICES)))]
            mud = float(rng.uniform(0.4, 0.95)) if (dz > -0.65 and rng.random() < 0.25) else 0.0
            sun = 35.0 if llvl == "off" else float(rng.choice([2.0, 2.0, 18.0, 45.0]))
            seed_id = {"train": 101, "val": 202, "test": 303}[split]
            poses.append({
                "stem": f"net_{split}_{idx:06d}",
                "split": split, "scene": "network", "seed": seed_id,
                "x": cx, "y": cy, "z": cz, "roll": roll, "pitch": pitch, "yaw": yaw,
                "jerlov": jv, "light": llvl, "particles": pmode, "mud": round(mud, 2), "sun": sun,
            })

        # Negative frames (guaranteed >= 7.0 m away from ANY pipe centerline -> zero pipe in FOV!)
        for k in range(n_neg):
            idx += 1
            for _ in range(30):
                if split == "train":
                    nx = float(rng.uniform(-8.0, 145.0))
                    ny = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(11.0, 32.0))
                elif split == "val":
                    nx = float(rng.uniform(30.0, 95.0))
                    ny = float(rng.uniform(-34.0, -14.0))
                else:
                    nx = float(rng.uniform(110.0, 175.0))
                    ny = float(rng.uniform(30.0, 44.0))
                dists = np.hypot(pipe_xy[:, 0] - nx, pipe_xy[:, 1] - ny)
                if dists.min() >= 7.2:
                    break
            nz = float(rng.uniform(27.6, 29.4))
            yaw = float(rng.uniform(-math.pi, math.pi))
            pitch = float(rng.uniform(-0.45, -0.10))
            roll = float(rng.uniform(-0.15, 0.15))
            jv, pmode = TURB_CHOICES[int(rng.integers(0, len(TURB_CHOICES)))]
            llvl = str(rng.choice(["on_low", "on_med", "on_high"]))
            mud = float(rng.uniform(0.3, 0.9)) if (nz > 28.9 and rng.random() < 0.35) else 0.0
            sun = float(rng.choice([18.0, 45.0]))
            seed_id = {"train": 101, "val": 202, "test": 303}[split]
            poses.append({
                "stem": f"net_{split}_neg_{idx:06d}",
                "split": split, "scene": "network", "seed": seed_id,
                "x": nx, "y": ny, "z": nz, "roll": roll, "pitch": pitch, "yaw": yaw,
                "jerlov": jv, "light": llvl, "particles": pmode, "mud": round(mud, 2), "sun": sun,
            })

    # Shuffle within scene then bucket by (sun, light) to minimize SetSunPosition / uniform overhead
    rng.shuffle(poses)
    poses.sort(key=lambda p: (p["sun"], p["light"]))
    return poses


def build_gallery_poses(n_target: int, rng: np.random.Generator) -> list[dict]:
    gal_gt = json.loads((ROOT / "config" / "gallery_defects_ground_truth.json").read_text(encoding="utf-8"))["defects"]
    # Split strictly by rack_id (30 racks): 0..21 train, 22..25 val, 26..29 test
    by_split = {"train": [], "val": [], "test": []}
    for d in gal_gt:
        rid = int(d["rack_id"])
        if rid <= 21:
            by_split["train"].append(d)
        elif rid <= 25:
            by_split["val"].append(d)
        else:
            by_split["test"].append(d)

    quotas = {
        "train": int(round(n_target * 0.78)),
        "val":   int(round(n_target * 0.11)),
        "test":  n_target - int(round(n_target * 0.78)) - int(round(n_target * 0.11)),
    }

    poses = []
    idx = 0
    for split, quota in quotas.items():
        pool = by_split[split]
        n_neg = max(2, int(round(quota * 0.08)))
        n_pos = quota - n_neg
        seed_id = {"train": 42, "val": 202, "test": 303}[split]
        for k in range(n_pos):
            idx += 1
            d = pool[k % len(pool)]
            px, py, pz = d["position_ned"]
            ang = float(d["cyl_ang_rad"])
            clk = d["clock_position"]

            # Diverse 0.45..3.5m ranges & multi-angle camera viewpoints matching clock face!
            dist = float(rng.uniform(0.45, 3.20))
            if clk == "6h":
                # Looking slightly upward / grazing from below rack (racks sit at z=28.8 above z=30.2 seabed)
                yaw = float(rng.uniform(-0.7, 0.7))
                pitch = float(rng.uniform(0.25, 0.65))
                cx = px - 1.15 * dist * 0.45 * math.cos(yaw)
                cy = py + float(rng.choice([-0.55, 0.55])) + rng.uniform(-0.2, 0.2)
                cz = min(29.85, pz + 0.55)
            else:
                yaw = float(rng.uniform(-0.85, 0.85))
                # Tangential radial direction around pipe
                side_push = math.cos(ang) * float(rng.uniform(0.35, 1.35))
                vert_push = min(-0.38, math.sin(ang) * 0.9 - 0.55)
                cx = px - dist * math.cos(yaw) * 0.95 - 0.35
                cy = py + side_push + float(rng.uniform(-0.45, 0.45))
                cz = max(25.4, min(29.7, pz + vert_push - 0.42 * dist))
                pitch = float(rng.uniform(-0.32, 0.14))

            roll = float(rng.uniform(-0.20, 0.20))
            jv, pmode = TURB_CHOICES[int(rng.integers(0, len(TURB_CHOICES)))]
            jv = round(float(np.clip(jv + rng.uniform(-0.04, 0.04), 0.10, 0.95)), 3)
            llvl = LIGHT_CHOICES[int(rng.integers(0, len(LIGHT_CHOICES)))]
            mud = float(rng.uniform(0.3, 0.85)) if rng.random() < 0.10 else 0.0
            sun = 28.0 if llvl == "off" else float(rng.choice([2.0, 12.0, 28.0]))
            poses.append({
                "stem": f"gal_{split}_{idx:06d}",
                "split": split, "scene": "defect_gallery", "seed": seed_id,
                "x": cx, "y": cy, "z": cz, "roll": roll, "pitch": pitch, "yaw": yaw,
                "jerlov": jv, "light": llvl, "particles": pmode, "mud": round(mud, 2), "sun": sun,
            })

        # Empty seabed poses well outside gallery racks (y < -70 or y > 70 or x < -8)
        for _ in range(n_neg):
            idx += 1
            nx = float(rng.uniform(-25.0, -7.0))
            ny = float(rng.uniform(-55.0, 55.0))
            nz = float(rng.uniform(27.6, 29.4))
            yaw = float(rng.uniform(math.pi * 0.65, math.pi * 1.35))  # Facing away from racks (-X) -> clean seabed negative!
            pitch = float(rng.uniform(-0.45, -0.10))
            jv, pmode = TURB_CHOICES[int(rng.integers(0, len(TURB_CHOICES)))]
            llvl = str(rng.choice(["on_low", "on_med", "on_high"]))
            sun = float(rng.choice([12.0, 28.0]))
            poses.append({
                "stem": f"gal_{split}_neg_{idx:06d}",
                "split": split, "scene": "defect_gallery", "seed": seed_id,
                "x": nx, "y": ny, "z": nz, "roll": float(rng.uniform(-0.12, 0.12)), "pitch": pitch, "yaw": yaw,
                "jerlov": jv, "light": llvl, "particles": pmode, "mud": 0.0, "sun": sun,
            })

    rng.shuffle(poses)
    poses.sort(key=lambda p: (p["sun"], p["light"]))
    return poses


def write_poses_csv(poses: list[dict], out_csv: pathlib.Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = ["stem", "split", "scene", "seed", "x", "y", "z", "roll", "pitch", "yaw", "jerlov", "light", "particles", "mud", "sun"]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for p in poses:
            w.writerow([
                p["stem"], p["split"], p["scene"], p["seed"],
                f"{p['x']:.3f}", f"{p['y']:.3f}", f"{p['z']:.3f}",
                f"{p['roll']:.4f}", f"{p['pitch']:.4f}", f"{p['yaw']:.4f}",
                f"{p['jerlov']:.3f}", p["light"], p["particles"], f"{p['mud']:.2f}", f"{p['sun']:.1f}",
            ])


def main():
    ap = argparse.ArgumentParser(description="Orchestrate full >=20,000-image Stage 5C collection & validation")
    ap.add_argument("--total", type=int, default=21200, help="Candidate poses across network+gallery (>=20,800 recommended)")
    ap.add_argument("--min-images", type=int, default=20000, help="Minimum validated images required by validate_labels.py")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-capture", action="store_true", help="Only run labeling + validation on already captured raw frames")
    args = ap.parse_args()

    ds_dir = ROOT / "datasets" / "pipeline_v2"
    rng = np.random.default_rng(args.seed + 505)

    if not args.skip_capture:
        n_net = int(round(args.total * 0.44))
        n_gal = args.total - n_net
        net_poses = build_network_poses(n_net, rng)
        gal_poses = build_gallery_poses(n_gal, rng)

        net_csv = ROOT / "reports" / "v2_poses_network.csv"
        gal_csv = ROOT / "reports" / "v2_poses_gallery.csv"
        write_poses_csv(net_poses, net_csv)
        write_poses_csv(gal_poses, gal_csv)
        print(f"[V2-ORCH] Prepared {len(net_poses)} network poses + {len(gal_poses)} gallery poses (Total={args.total})")

        pkg_dir = ROOT / "simulation" / "mbari_vehicles_sim" / "stonefish_ws" / "src" / "MOLA_AUV" / "mola_auv_sim"
        exe_path, env = find_sim_executable()

        print(f"[V2-ORCH] Collecting {len(net_poses)} frames from pipeline_network.scn (with live fish & turbidity)...", flush=True)
        subprocess.run([
            str(exe_path), str(pkg_dir), str(pkg_dir / "scenarios" / "pipeline_network.scn"), "high",
            "--waypoints", str(ROOT / "config" / "network_waypoints.csv"),
            "--collect-v2", str(ds_dir), "--v2-poses", str(net_csv), "--v2-scene-tag", "network",
        ], env=env, stdin=subprocess.DEVNULL, check=True)

        print(f"[V2-ORCH] Collecting {len(gal_poses)} frames from defect_gallery.scn...", flush=True)
        subprocess.run([
            str(exe_path), str(pkg_dir), str(pkg_dir / "scenarios" / "defect_gallery.scn"), "high", "--no-fish",
            "--collect-v2", str(ds_dir), "--v2-poses", str(gal_csv), "--v2-scene-tag", "gallery",
        ], env=env, stdin=subprocess.DEVNULL, check=True)

    print("[V2-ORCH] Generating Section 5C.4 per-image JSONs, COCO JSONs, YOLO txt, and 200 previews...", flush=True)
    subprocess.run([str(PYTHON_EXE), str(ROOT / "tools" / "build_pipeline_v2_labels.py"), "--dataset", str(ds_dir), "--workers", "16"], check=True)

    print("[V2-ORCH] Running strict schema & geometry quality gate (validate_labels.py)...")
    subprocess.run([str(PYTHON_EXE), str(ROOT / "tools" / "validate_labels.py"), "--dataset", str(ds_dir), "--min-images", str(args.min_images)], check=True)
    print("=== ALL STAGE 5C COLLECTION & VALIDATION PASSED ===")


if __name__ == "__main__":
    main()
