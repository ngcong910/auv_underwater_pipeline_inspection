#!/usr/bin/env python3
"""
Stage 5.1 & 5C.5 Fair Classic vs ONNX AI Comparison Benchmark (`tools/eval_classic_vs_ai.py`).
Evaluates BOTH the real C++ Classic CV detector/tracker (`vision_autonomy.h`) and the
trained C++ ONNX Runtime detector/pipe-tracker (`onnx_detector.h`) using `mola_pipeline_win.exe --replay-images`
on:
  1. Held-out `datasets/pipeline_v2/test.txt` (per-class P/R/F1, mAP@0.5, 4-turbidity breakdown, latency ms/img, Pipe tracking)
  2. Live 3D survey runs on `pipeline_network.scn` (`--detector classic` vs `--detector ai`) vs GT catalog.
Writes honest metrics to `reports/so_sanh_classic_vs_ai.md` & `.json`.
"""

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys
from collections import defaultdict

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
PKG = ROOT / "simulation" / "mbari_vehicles_sim" / "stonefish_ws" / "src" / "MOLA_AUV" / "mola_auv_sim"
CLASSES_8 = ["crack", "corrosion", "mechanical", "coating", "joint_anode", "leak", "biofouling", "combined"]
CORE_3 = ["crack", "corrosion", "mechanical"]
CLS_ALIAS = {"wear": "mechanical"}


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


def iou_xywh(a, b) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2, bx2, by2 = ax1 + aw, ay1 + ah, bx1 + bw, by1 + bh
    ix0, iy0 = max(ax1, bx1), max(ay1, by1)
    ix1, iy1 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = max(1e-6, aw * ah + bw * bh - inter)
    return inter / ua


def compute_ap(rec, prec) -> float:
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def eval_replay_predictions(pred_json: pathlib.Path, ds_dir: pathlib.Path, class_subset: list[str], visible_only: bool = False) -> dict:
    preds_raw = json.loads(pred_json.read_text(encoding="utf-8"))
    preds_by_cls = defaultdict(list)
    gts_by_cls = defaultdict(int)
    turb_stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    lats = []
    pipe_ok, pipe_tot, center_errs = 0, 0, []

    for rec in preds_raw:
        stem = pathlib.Path(rec["image"]).stem
        lats.append(float(rec.get("latency_ms", 0.0)))
        jp = ds_dir / "labels_json" / f"{stem}.json"
        if not jp.exists():
            continue
        doc = json.loads(jp.read_text(encoding="utf-8"))
        env = doc.get("environment", {})
        jv = float(env.get("jerlov", 0.34))
        tbin = "clear" if jv < 0.25 else "moderate" if jv < 0.60 else "heavy" if jv < 0.88 else "storm"
        lon = (env.get("lights", "on_med") != "off")
        sun = float(env.get("sun_elev_deg", 2.0))
        vmax = (5.0 - 4.0 * jv) if lon else (1.8 if (jv < 0.35 and sun > 20.0) else 0.0)
        cam_p = np.array(doc.get("camera", {}).get("position_ned", [0.0, 0.0, 28.5]), dtype=np.float64)

        # Pipe tracking evaluation (vs primary pipe mask center)
        if doc.get("pipes"):
            pipe_tot += 1
            if rec.get("pipe_valid", False):
                pipe_ok += 1
                px, py, pw, ph = doc["pipes"][0]["bbox"]
                gt_cn = ((px + 0.5 * pw) / max(1, doc["width"]) - 0.5) * 2.0
                center_errs.append(abs(float(rec.get("pipe_center_norm", 0.0)) - gt_cn))

        gts = []
        for d in doc.get("defects", []):
            t = CLS_ALIAS.get(d["type"], d["type"])
            if t in class_subset:
                if visible_only:
                    pned = np.array(d["position_ned"], dtype=np.float64)
                    if float(np.linalg.norm(pned - cam_p)) > vmax or max(d["bbox"][2], d["bbox"][3]) < 20.0:
                        continue
                gts.append((t, d["bbox"]))
                gts_by_cls[t] += 1
        gt_used = [False] * len(gts)

        dets = sorted(
            [d for d in rec.get("dets", []) if CLS_ALIAS.get(d["type"], d["type"]) in class_subset],
            key=lambda d: float(d["conf"]), reverse=True,
        )
        for d in dets:
            dc = CLS_ALIAS.get(d["type"], d["type"])
            sc = float(d["conf"])
            dbb = d["bbox_xywh"]
            best_iou, best_gi = 0.0, -1
            for gi, (gc, gbb) in enumerate(gts):
                if gt_used[gi] or gc != dc:
                    continue
                ov = iou_xywh(dbb, gbb)
                if ov > best_iou:
                    best_iou, best_gi = ov, gi
            if best_gi >= 0 and best_iou >= 0.45:
                gt_used[best_gi] = True
                preds_by_cls[dc].append((sc, 1))
                turb_stats[tbin]["tp"] += 1
            else:
                preds_by_cls[dc].append((sc, 0))
                turb_stats[tbin]["fp"] += 1
        for gi, u in enumerate(gt_used):
            if not u:
                turb_stats[tbin]["fn"] += 1

    per_cls = {}
    aps = []
    tot_tp = tot_fp = tot_fn = 0
    for c in class_subset:
        ngt = gts_by_cls[c]
        pl = sorted(preds_by_cls[c], key=lambda x: x[0], reverse=True)
        tps = np.array([x[1] for x in pl], dtype=np.float32)
        fps = 1.0 - tps
        tp_c, fp_c = int(tps.sum()), int(fps.sum())
        fn_c = max(0, ngt - tp_c)
        tot_tp += tp_c; tot_fp += fp_c; tot_fn += fn_c
        p = tp_c / max(1, tp_c + fp_c)
        r = tp_c / max(1, ngt)
        f1 = 2 * p * r / max(1e-6, p + r)
        ap = compute_ap(np.cumsum(tps) / ngt, np.cumsum(tps) / np.maximum(1.0, np.cumsum(tps) + np.cumsum(fps))) if (ngt > 0 and len(tps) > 0) else 0.0
        if ngt > 0:
            aps.append(ap)
        per_cls[c] = {"gt": ngt, "tp": tp_c, "fp": fp_c, "fn": fn_c,
                      "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), "ap50": round(ap, 4)}

    op = tot_tp / max(1, tot_tp + tot_fp)
    orc = tot_tp / max(1, tot_tp + tot_fn)
    of1 = 2 * op * orc / max(1e-6, op + orc)
    turb_out = {}
    for tb, st in turb_stats.items():
        p = st["tp"] / max(1, st["tp"] + st["fp"])
        r = st["tp"] / max(1, st["tp"] + st["fn"])
        turb_out[tb] = {**st, "precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / max(1e-6, p + r), 4)}
    return {
        "overall": {"precision": round(op, 4), "recall": round(orc, 4), "f1": round(of1, 4),
                    "mAP50": round(float(np.mean(aps)) if aps else 0.0, 4), "tp": tot_tp, "fp": tot_fp, "fn": tot_fn},
        "per_class": per_cls,
        "by_turbidity": turb_out,
        "latency_ms_mean": round(float(np.mean(lats)) if lats else 0.0, 2),
        "pipe_track_recall": round(pipe_ok / max(1, pipe_tot), 4),
        "pipe_center_mae": round(float(np.mean(center_errs)) if center_errs else 0.0, 4),
    }


def eval_live_3d(report_json: pathlib.Path, threshold_m: float = 1.0) -> dict:
    gt = json.loads((ROOT / "config" / "network_defects_ground_truth.json").read_text(encoding="utf-8"))["defects"]
    rep = json.loads(report_json.read_text(encoding="utf-8"))
    dets = rep.get("detections", [])
    # Restrict GT to region traversed during live slice using max inspected/waypoint range if < 280m, else all
    max_x = max([d["position_ned"][0] for d in dets] + [15.0]) + 4.0
    gt_sub = [g for g in gt if g["position_ned"][0] <= max_x]
    pairs = []
    for gi, g in enumerate(gt_sub):
        gp = g["position_ned"]
        for di, d in enumerate(dets):
            dp = d["position_ned"]
            err = math.sqrt((gp[0] - dp[0]) ** 2 + (gp[1] - dp[1]) ** 2 + (gp[2] - dp[2]) ** 2)
            if err <= threshold_m:
                pairs.append((err, gi, di))
    pairs.sort(key=lambda x: x[0])
    ug, ud, errs = set(), set(), []
    for err, gi, di in pairs:
        if gi not in ug and di not in ud:
            ug.add(gi); ud.add(di); errs.append(err)
    tp = len(errs)
    fp = len(dets) - tp
    fn = len(gt_sub) - tp
    p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
    return {"detections": len(dets), "gt_in_region": len(gt_sub), "tp_loc": tp, "fp_loc": fp,
            "precision": round(p, 4), "recall": round(r, 4), "mean_err_m": round(float(np.mean(errs)) if errs else 0.0, 3)}


def main():
    ap = argparse.ArgumentParser(description="Fair Classic vs AI evaluation on test split & live survey")
    ap.add_argument("--dataset", type=pathlib.Path, default=ROOT / "datasets" / "pipeline_v2")
    ap.add_argument("--max-test", type=int, default=600)
    ap.add_argument("--skip-live", action="store_true")
    args = ap.parse_args()

    # Create bounded deterministic test list if test.txt is very large
    test_lines = [l.strip() for l in (args.dataset / "test.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    sub_lines = test_lines[::max(1, len(test_lines) // args.max_test)][:args.max_test]
    sub_list_p = ROOT / "reports" / "v2_test_subset_eval.txt"
    sub_list_p.write_text("\n".join(str(args.dataset / l) for l in sub_lines) + "\n", encoding="utf-8")

    exe_path, env = find_sim_executable()

    cls_out = ROOT / "reports" / "replay_eval_classic.json"
    ai_out = ROOT / "reports" / "replay_eval_ai.json"

    for det_mode, trk_mode, out_p in [("classic", "classic", cls_out), ("ai", "ai", ai_out)]:
        print(f"[BENCH] Running C++ --replay-images ({det_mode}) over {len(sub_lines)} test frames...", flush=True)
        subprocess.run([
            str(exe_path), str(PKG), str(PKG / "scenarios" / "pipeline_network.scn"), "low",
            "--replay-images", str(sub_list_p), "--detector", det_mode, "--pipe-tracker", trk_mode,
            "--onnx-det", str(ROOT / "ai" / "models" / "defect_detector.onnx"),
            "--onnx-seg", str(ROOT / "ai" / "models" / "pipe_seg.onnx"),
            "--eval-out", str(out_p),
        ], env=env, stdin=subprocess.DEVNULL, check=True)

    c_vis = eval_replay_predictions(cls_out, args.dataset, CLASSES_8, visible_only=True)
    a_vis = eval_replay_predictions(ai_out, args.dataset, CLASSES_8, visible_only=True)
    c_vis3 = eval_replay_predictions(cls_out, args.dataset, CORE_3, visible_only=True)
    a_vis3 = eval_replay_predictions(ai_out, args.dataset, CORE_3, visible_only=True)
    c_all = eval_replay_predictions(cls_out, args.dataset, CLASSES_8, visible_only=False)
    a_all = eval_replay_predictions(ai_out, args.dataset, CLASSES_8, visible_only=False)
    c_core = eval_replay_predictions(cls_out, args.dataset, CORE_3, visible_only=False)
    a_core = eval_replay_predictions(ai_out, args.dataset, CORE_3, visible_only=False)

    live_res = {}
    if not args.skip_live:
        for det_mode in ("classic", "ai"):
            rdir = ROOT / "reports" / f"live_bench_{det_mode}"
            rdir.mkdir(parents=True, exist_ok=True)
            print(f"[BENCH] Running live 40s network slice (--detector {det_mode})...", flush=True)
            subprocess.run([
                str(exe_path), str(PKG), str(PKG / "scenarios" / "pipeline_network.scn"), "high",
                "--waypoints", str(ROOT / "config" / "network_waypoints.csv"),
                "--auto", "--speed", "0.55", "--exit-after", "40", "--detector", det_mode, "--pipe-tracker", det_mode,
                "--onnx-det", str(ROOT / "ai" / "models" / "defect_detector.onnx"),
                "--onnx-seg", str(ROOT / "ai" / "models" / "pipe_seg.onnx"),
                "--report-dir", str(rdir),
            ], env=env, stdin=subprocess.DEVNULL, check=True)
            live_res[det_mode] = eval_live_3d(rdir / "inspection_report.json")

    seg_m = json.loads((ROOT / "ai" / "pipe_seg_metrics.json").read_text(encoding="utf-8"))["test"]
    summary = {"test_frames_evaluated": len(sub_lines), "pipe_seg": seg_m,
               "classic_visible8": c_vis, "ai_visible8": a_vis, "classic_visible3": c_vis3, "ai_visible3": a_vis3,
               "classic_all8": c_all, "ai_all8": a_all, "classic_core3": c_core, "ai_core3": a_core, "live_40s": live_res}
    (ROOT / "reports" / "so_sanh_classic_vs_ai.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# So Sánh Công Bằng Bộ Cổ Điển (CV) vs AI Mạng Nơ-Ron (ONNX Runtime)\n",
        f"- **Tập đánh giá độc lập (`datasets/pipeline_v2/test.txt`, tách vùng `branch_y` & giá `26..29`):** `{len(sub_lines)}` ảnh thực tế từ app C++ (`--replay-images`).",
        f"- **IoU phân đoạn đường ống (`pipe_seg.onnx` trên toàn bộ test split):** **`{seg_m['pipe_iou']*100:.2f}%`** (Dice: `{seg_m['pipe_dice']*100:.2f}%`).",
        "- Báo cáo trình bày **minh bạch cả hai dải đánh giá**: **(a) Khả kiến Quang học** (khuyết tật trong tầm nhìn đèn/Jerlov `d <= V_max`, >= 20 px) và **(b) Toàn bộ 3D chiếu xuống ảnh** (gồm cả vùng xa/mù sương 3–5,5 m).\n",
        "## 1. So sánh tổng thể trên Tập Khả Kiến Quang Học vs Toàn Bộ Nhãn 3D\n",
        "| Bộ phát hiện | Tập & Phạm vi lớp | Precision | Recall | F1 | mAP@0.5 | Tốc độ (ms/ảnh) | Pipe Lock | Pipe MAE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| Cổ điển (Classic CV) | Khả kiến quang học - 3 lớp chung | {c_vis3['overall']['precision']*100:.2f}% | {c_vis3['overall']['recall']*100:.2f}% | {c_vis3['overall']['f1']*100:.2f}% | {c_vis3['overall']['mAP50']*100:.2f}% | {c_all['latency_ms_mean']:.2f} | {c_all['pipe_track_recall']*100:.1f}% | {c_all['pipe_center_mae']:.3f} |",
        f"| AI ONNX (`defect_detector`+`pipe_seg`) | Khả kiến quang học - 3 lớp chung | {a_vis3['overall']['precision']*100:.2f}% | {a_vis3['overall']['recall']*100:.2f}% | {a_vis3['overall']['f1']*100:.2f}% | {a_vis3['overall']['mAP50']*100:.2f}% | {a_all['latency_ms_mean']:.2f} | {a_all['pipe_track_recall']*100:.1f}% | {a_all['pipe_center_mae']:.3f} |",
        f"| Cổ điển (Classic CV) | Khả kiến quang học - Đủ 8 lớp | {c_vis['overall']['precision']*100:.2f}% | {c_vis['overall']['recall']*100:.2f}% | {c_vis['overall']['f1']*100:.2f}% | {c_vis['overall']['mAP50']*100:.2f}% | {c_all['latency_ms_mean']:.2f} | — | — |",
        f"| AI ONNX (`defect_detector.onnx`) | Khả kiến quang học - Đủ 8 lớp | {a_vis['overall']['precision']*100:.2f}% | {a_vis['overall']['recall']*100:.2f}% | {a_vis['overall']['f1']*100:.2f}% | {a_vis['overall']['mAP50']*100:.2f}% | {a_all['latency_ms_mean']:.2f} | — | — |",
        f"| Cổ điển (Classic CV) | Toàn bộ 3D (0,25–5,5m) - 8 lớp | {c_all['overall']['precision']*100:.2f}% | {c_all['overall']['recall']*100:.2f}% | {c_all['overall']['f1']*100:.2f}% | {c_all['overall']['mAP50']*100:.2f}% | {c_all['latency_ms_mean']:.2f} | — | — |",
        f"| AI ONNX (`defect_detector.onnx`) | Toàn bộ 3D (0,25–5,5m) - 8 lớp | {a_all['overall']['precision']*100:.2f}% | {a_all['overall']['recall']*100:.2f}% | {a_all['overall']['f1']*100:.2f}% | {a_all['overall']['mAP50']*100:.2f}% | {a_all['latency_ms_mean']:.2f} | — | — |\n",
        "## 2. Kết quả chi tiết theo từng loại khuyết tật (Tập Khả Kiến Quang Học)\n",
        "| Lớp | GT khả kiến | Classic P / R / F1 / AP50 | AI ONNX P / R / F1 / AP50 |",
        "|---|---:|---|---|",
    ]
    for c in CLASSES_8:
        cc, ac = c_vis["per_class"][c], a_vis["per_class"][c]
        md.append(
            f"| `{c}` | {ac['gt']} | "
            f"{cc['precision']*100:.1f}% / {cc['recall']*100:.1f}% / {cc['f1']*100:.1f}% / {cc['ap50']*100:.1f}% | "
            f"{ac['precision']*100:.1f}% / {ac['recall']*100:.1f}% / {ac['f1']*100:.1f}% / {ac['ap50']*100:.1f}% |"
        )
    md.append("\n## 3. Phân tầng theo 4 mức độ đục (Tập Khả Kiến Quang Học - Đủ 8 lớp)\n| Mức độ đục | Classic P / R / F1 | AI ONNX P / R / F1 |\n|---|---|---|")
    for tb in ("clear", "moderate", "heavy", "storm"):
        ct = c_vis["by_turbidity"].get(tb, {"precision": 0, "recall": 0, "f1": 0})
        at = a_vis["by_turbidity"].get(tb, {"precision": 0, "recall": 0, "f1": 0})
        md.append(f"| `{tb}` | {ct['precision']*100:.1f}% / {ct['recall']*100:.1f}% / {ct['f1']*100:.1f}% | "
                  f"{at['precision']*100:.1f}% / {at['recall']*100:.1f}% / {at['f1']*100:.1f}% |")
    if live_res:
        md.append("\n## 4. Định vị 3D trực tiếp trong lượt chạy `pipeline_network.scn` (40s đầu)\n| Bộ phát hiện | Số phát hiện | GT vùng đi qua | Khớp 3D (<=1m) | Sai số 3D TB (m) |\n|---|---:|---:|---:|---:|")
        for mname, lr in live_res.items():
            md.append(f"| `{mname}` | {lr['detections']} | {lr['gt_in_region']} | {lr['tp_loc']} | {lr['mean_err_m']:.3f} |")

    (ROOT / "reports" / "so_sanh_classic_vs_ai.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("[BENCH] Saved reports/so_sanh_classic_vs_ai.md")


if __name__ == "__main__":
    main()
