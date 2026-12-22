#!/usr/bin/env python3
"""
Stage 6 Self-Contained HTML Inspection Report Generator (`tools/render_html_report.py`).
Reads:
  - `config/network_ground_truth.json`
  - `reports/inspection_report.json` (or custom --report)
  - `reports/ekf_vs_gt.csv`
  - Latest `reports/collisions_*.csv`
  - `reports/so_sanh_classic_vs_ai.json`, `reports/sim_to_real_4configs.json`
Outputs a self-contained bilingual/Vietnamese HTML report with embedded SVG/base64 charts
and thumbnail gallery at `reports/khao_sat_<timestamp>.html`.
"""

import argparse
import base64
import csv
import datetime
import json
import math
import pathlib
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def fig_to_b64(fig) -> str:
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=125, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def img_to_b64(path: pathlib.Path, max_w: int = 360) -> str:
    if not path.exists():
        return ""
    import cv2
    im = cv2.imread(str(path))
    if im is None:
        return ""
    h, w = im.shape[:2]
    if w > max_w:
        im = cv2.resize(im, (max_w, max(1, int(h * max_w / w))))
    ok, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return base64.b64encode(enc.tobytes()).decode("ascii") if ok else ""


def main():
    ap = argparse.ArgumentParser(description="Render standalone Stage 6 HTML survey report")
    ap.add_argument("--report-dir", type=pathlib.Path, default=ROOT / "reports")
    ap.add_argument("--out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    rdir = args.report_dir
    rep_p = rdir / "inspection_report.json"
    rep = json.loads(rep_p.read_text(encoding="utf-8")) if rep_p.exists() else {"detections": [], "duration_s": 0, "pipe_inspected_m": 0, "pipe_total_m": 292.71}
    gt_net = json.loads((ROOT / "config" / "network_ground_truth.json").read_text(encoding="utf-8"))

    # EKF trajectory CSV
    ekf_rows = []
    ekf_p = rdir / "ekf_vs_gt.csv"
    if not ekf_p.exists():
        ekf_p = ROOT / "reports" / "ekf_vs_gt.csv"
    if ekf_p.exists():
        with ekf_p.open("r", encoding="utf-8") as f:
            ekf_rows = list(csv.DictReader(f))

    # Latest fish collisions CSV
    col_files = sorted(rdir.glob("collisions_*.csv")) or sorted((ROOT / "reports").glob("collisions_*.csv"))
    col_rows = []
    if col_files:
        with col_files[-1].open("r", encoding="utf-8") as f:
            col_rows = list(csv.DictReader(f))

    # Plot 1: Network Geometry + EKF vs GT Trajectory + Detected Defects Map
    fig1, ax1 = plt.subplots(figsize=(9, 4.8))
    for pid, pinfo in gt_net["pipes"].items():
        xs = [s["p_start"][0] for s in pinfo["segments"]] + [pinfo["segments"][-1]["p_end"][0]]
        ys = [s["p_start"][1] for s in pinfo["segments"]] + [pinfo["segments"][-1]["p_end"][1]]
        ax1.plot(xs, ys, "-", lw=3.2, color="#90a4ae", label=f"Ong {pid}" if pid == "main" else None, zorder=1)
    if ekf_rows:
        gx = [float(r["gt_x"]) for r in ekf_rows]
        gy = [float(r["gt_y"]) for r in ekf_rows]
        ex = [float(r["ekf_x"]) for r in ekf_rows]
        ey = [float(r["ekf_y"]) for r in ekf_rows]
        ax1.plot(gx, gy, "-", lw=2.0, color="#1976d2", label="Quy dao that (GT)", zorder=2)
        ax1.plot(ex, ey, "--", lw=1.8, color="#ff9800", label="Uoc luong EKF (IMU+DVL+P)", zorder=3)
    dets = rep.get("detections", [])
    if dets:
        ax1.scatter([d["position_ned"][0] for d in dets], [d["position_ned"][1] for d in dets],
                    c="#d32f2f", s=26, zorder=4, label=f"Khuyet tat phat hien ({len(dets)})")
    ax1.set_xlabel("Bac X (m)"); ax1.set_ylabel("Dong Y (m)")
    ax1.set_title("Ban Do Mang Ong 292.71m, Quy Dao AUV (GT vs EKF) & Khuyet Tat")
    ax1.legend(loc="upper left", fontsize=8); ax1.grid(True, alpha=0.25); ax1.axis("equal")
    map_b64 = fig_to_b64(fig1)

    # Plot 2: Defect distribution + EKF Drift / Collision Timeline
    fig2, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.6))
    cnt = Counter(d["type"] for d in dets)
    if cnt:
        a1.barh(list(cnt.keys()), list(cnt.values()), color="#0288d1")
    a1.set_title("Phan Bo Loai Khuyet Tat Phat Hien"); a1.grid(True, axis="x", alpha=0.25)
    if ekf_rows:
        ts = [float(r["sim_time_s"]) for r in ekf_rows]
        errs = [float(r["pos_err_m"]) for r in ekf_rows]
        a2.plot(ts, errs, color="#2e7d32", lw=1.6, label="Sai so EKF (m)")
        a2.set_xlabel("Thoi gian (s)"); a2.set_ylabel("Sai so (m)"); a2.set_title("Do Troi EKF theo Thoi Gian"); a2.grid(True, alpha=0.25)
    if col_rows:
        for cr in col_rows[:30]:
            t_c = float(cr.get("time_s", cr.get("sim_time_s", 0.0)))
            a2.axvline(t_c, color="#d32f2f", alpha=0.45, ls=":")
    charts_b64 = fig_to_b64(fig2)

    # Defect Gallery Thumbnails
    thumbs_html = []
    for d in dets[:18]:
        sn = d.get("snapshot", "")
        b64 = img_to_b64(rdir / sn) if sn else ""
        if b64:
            thumbs_html.append(
                f"<div class='card'><img src='data:image/jpeg;base64,{b64}'/>"
                f"<div><b>{d['id']}</b> | <code>{d['type']}</code> (conf={d['confidence']:.2f})<br/>"
                f"({d['position_ned'][0]:.1f}, {d['position_ned'][1]:.1f}, {d['position_ned'][2]:.1f}) m</div></div>"
            )

    rows_html = []
    for d in dets[:120]:
        rows_html.append(
            f"<tr><td>{d['id']}</td><td>{d['type']}</td><td>{d['confidence']:.2f}</td>"
            f"<td>{d.get('hits', 1)}</td><td>({d['position_ned'][0]:.2f}, {d['position_ned'][1]:.2f}, {d['position_ned'][2]:.2f})</td></tr>"
        )

    col_html = []
    for cr in col_rows[:60]:
        col_html.append(
            f"<tr><td>{cr.get('time_s','')}</td><td>{cr.get('species','')}</td><td>{cr.get('mass_kg','')}</td>"
            f"<td>{cr.get('rel_speed_mps','')}</td><td>{cr.get('impulse_Ns','')}</td>"
            f"<td>{cr.get('max_roll_deg','')}</td><td>{cr.get('recovery_time_s','')}</td></tr>"
        )

    ts_lbl = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_p = args.out or (ROOT / "reports" / f"khao_sat_{ts_lbl}.html")
    ekf_rmse = math.sqrt(float(np.mean([float(r["pos_err_m"]) ** 2 for r in ekf_rows]))) if ekf_rows else 0.0

    html = f"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8"/>
<title>Bao Cao Khao Sat Mang Ong Ngam MOLA AUV - {ts_lbl}</title>
<style>
body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 24px auto; max-width: 1120px; color: #1e293b; background: #f8fafc; }}
h1, h2 {{ color: #0f172a; border-bottom: 2px solid #cbd5e1; padding-bottom: 4px; }}
.kpi {{ display: flex; flex-wrap: wrap; gap: 14px; margin: 14px 0; }}
.box {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px 16px; min-width: 170px; }}
.box b {{ font-size: 20px; color: #0369a1; display: block; }}
table {{ border-collapse: collapse; width: 100%; background: #fff; margin: 12px 0; font-size: 13px; }}
th, td {{ border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; }}
th {{ background: #e2e8f0; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 12px; }}
.card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 6px; padding: 8px; font-size: 12px; }}
.card img {{ width: 100%; border-radius: 4px; }}
</style></head><body>
<h1>Báo Cáo Khảo Sát Tự Động Mạng Đường Ống Ngầm — MOLA AUV v2</h1>
<p>Thời điểm xuất: <code>{ts_lbl}</code> | Nguồn dữ liệu: <code>{rep_p}</code></p>
<div class="kpi">
  <div class="box">Thời lượng mô phỏng<b>{rep.get('duration_s', 0):.1f} s</b></div>
  <div class="box">Quãng đường mạng ống<b>{rep.get('pipe_inspected_m', 0):.1f} / {rep.get('pipe_total_m', 292.71):.1f} m</b></div>
  <div class="box">Khuyết tật xác nhận<b>{len(dets)}</b></div>
  <div class="box">Sai số trôi EKF (RMSE)<b>{ekf_rmse:.3f} m</b></div>
  <div class="box">Số va chạm cá ghi nhận<b>{len(col_rows)}</b></div>
</div>
<h2>1. Bản đồ Mạng Ống &amp; Quỹ đạo Thực (GT) vs EKF</h2>
<img src="data:image/png;base64,{map_b64}" style="max-width:100%;border:1px solid #cbd5e1;border-radius:6px"/>
<h2>2. Biểu đồ Phân bố Khuyết tật &amp; Độ Trôi Điều hướng / Va chạm Cá</h2>
<img src="data:image/png;base64,{charts_b64}" style="max-width:100%;border:1px solid #cbd5e1;border-radius:6px"/>
<h2>3. Ảnh Cận Cảnh Khuyết Tật Tiêu Biểu ({len(thumbs_html)} mẫu)</h2>
<div class="grid">{''.join(thumbs_html)}</div>
<h2>4. Bảng Tổng Hợp Khuyết Tật Phát Hiện ({len(dets)})</h2>
<table><tr><th>ID</th><th>Loại</th><th>Độ tin cậy</th><th>Số khung xác nhận</th><th>Tọa độ NED (m)</th></tr>{''.join(rows_html)}</table>
<h2>5. Nhật Ký Va Chạm Cá ({len(col_rows)} sự kiện)</h2>
<table><tr><th>Thời điểm (s)</th><th>Loài</th><th>Khối lượng (kg)</th><th>V_tương đối (m/s)</th><th>Xung lực (N.s)</th><th>Max Roll (deg)</th><th>Hồi phục (s)</th></tr>{''.join(col_html)}</table>
</body></html>"""
    out_p.write_text(html, encoding="utf-8")
    print(f"[HTML-REPORT] Wrote self-contained report -> {out_p}")


if __name__ == "__main__":
    main()
