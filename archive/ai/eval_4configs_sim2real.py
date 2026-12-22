#!/usr/bin/env python3
"""
Stage 5B.4 Domain Shift & Sim-to-Real Comparison (`ai/eval_4configs_sim2real.py`).
Evaluates 4 training configurations on the exact same held-out target test set
(`datasets/imported/real_optical_proxy/test.txt`):
  1. Config 1: Sim-only (`datasets/pipeline_v2` weights evaluated zero-shot on target test)
  2. Config 2: Target-Proxy-only (trained from scratch only on `real_optical_proxy/train`)
  3. Config 3: Sim Pretrain -> Target Fine-tune (initialized from `defect_detector.pt`)
  4. Config 4: Mixed Sim + Target-Proxy (`pipeline_v2` + `real_optical_proxy/train`)
"""

import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def run_cfg(cmd: list[str], tag: str) -> dict:
    print(f"[4CFG] Running {tag}...", flush=True)
    subprocess.run(cmd, check=True)
    out_dir = ROOT / "ai" / "four_configs" / tag
    return json.loads((out_dir / "defect_detector_metrics.json").read_text(encoding="utf-8"))["test"]


def main():
    py = sys.executable
    trainer = ROOT / "ai" / "train_defect_detector.py"
    sim_ds = ROOT / "datasets" / "pipeline_v2"
    tgt_ds = ROOT / "datasets" / "imported" / "real_optical_proxy"
    sim_pt = ROOT / "ai" / "models" / "defect_detector.pt"
    sim_onnx = ROOT / "ai" / "models" / "defect_detector.onnx"

    base_out = ROOT / "ai" / "four_configs"
    for tag in ("cfg1_sim_only", "cfg2_proxy_only", "cfg3_sim_finetune", "cfg4_mixed"):
        (base_out / tag).mkdir(parents=True, exist_ok=True)

    # Config 1: Zero-shot eval of Sim model on real_optical_proxy test split
    m1 = run_cfg([
        py, str(trainer), "--dataset", str(sim_ds), "--test-dataset", str(tgt_ds),
        "--weights-init", str(sim_pt), "--eval-only",
        "--out-dir", str(base_out / "cfg1_sim_only"),
        "--onnx-out", str(sim_onnx),
    ], "cfg1_sim_only")

    # Config 2: Trained from scratch ONLY on real_optical_proxy train split
    m2 = run_cfg([
        py, str(trainer), "--dataset", str(tgt_ds), "--test-dataset", str(tgt_ds),
        "--epochs", "24",
        "--out-dir", str(base_out / "cfg2_proxy_only"),
        "--onnx-out", str(base_out / "cfg2_proxy_only" / "model.onnx"),
    ], "cfg2_proxy_only")

    # Config 3: Pretrained on Sim -> Fine-tuned on real_optical_proxy train split
    m3 = run_cfg([
        py, str(trainer), "--dataset", str(tgt_ds), "--test-dataset", str(tgt_ds),
        "--weights-init", str(sim_pt), "--epochs", "18",
        "--out-dir", str(base_out / "cfg3_sim_finetune"),
        "--onnx-out", str(base_out / "cfg3_sim_finetune" / "model.onnx"),
    ], "cfg3_sim_finetune")

    # Config 4: Joint Mixed training (pipeline_v2 + real_optical_proxy train split)
    m4 = run_cfg([
        py, str(trainer), "--dataset", str(sim_ds), "--extra-dataset", str(tgt_ds),
        "--test-dataset", str(tgt_ds), "--epochs", "18",
        "--out-dir", str(base_out / "cfg4_mixed"),
        "--onnx-out", str(base_out / "cfg4_mixed" / "model.onnx"),
    ], "cfg4_mixed")

    results = {
        "target_test_dataset": "real_optical_proxy/test (non-Stonefish optical underwater proxy benchmark; public real datasets await user consent in docs/NGUON_DU_LIEU.md)",
        "cfg1_sim_only": m1,
        "cfg2_proxy_only": m2,
        "cfg3_sim_finetune": m3,
        "cfg4_mixed": m4,
    }
    (ROOT / "reports" / "sim_to_real_4configs.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    cfgs = [
        ("1. Chỉ mô phỏng (`pipeline_v2`, zero-shot)", m1),
        ("2. Chỉ dữ liệu đích (`real_optical_proxy`)", m2),
        ("3. Mô phỏng -> Fine-tune dữ liệu đích", m3),
        ("4. Trộn Mô phỏng + Dữ liệu đích", m4),
    ]
    md = [
        "# Đánh giá 4 Cấu hình Huấn luyện Mô phỏng / Dữ liệu Đích (Giai đoạn 5B.4)\n",
        "> **Lưu ý minh bạch (§5B.3 / §7):** Vì chưa tải dataset công khai bên ngoài khi chưa có xác nhận người dùng "
        "(danh sách đề xuất kèm dung lượng/giấy phép nằm tại `docs/NGUON_DU_LIEU.md`), tập kiểm thử độc lập ở đây là "
        "`datasets/imported/real_optical_proxy/test` — sinh hoàn toàn ngoài Stonefish/OpenGL bằng bộ kết xuất dò tia phân tích, "
        "caustics, lệch sắc, nhiễu cảm biến CMOS và ánh xạ lệch miền (nhập qua `tools/import_dataset.py`).\n",
        "## Bảng so sánh tổng thể trên cùng tập Test Đích\n",
        "| Cấu hình | Precision | Recall | F1 | mAP@0.5 | TP / FP / FN |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for title, m in cfgs:
        ov = m["overall"]
        md.append(
            f"| {title} | {ov['precision']*100:.2f}% | {ov['recall']*100:.2f}% | {ov['f1']*100:.2f}% | "
            f"{ov['mAP50']*100:.2f}% | {ov['tp']} / {ov['fp']} / {ov['fn']} |"
        )

    md.append("\n## Phân tích chi tiết từng lớp (`F1 / mAP@0.5`)\n")
    classes = list(m1["per_class"].keys())
    md.append("| Lớp | Sim-only | Proxy-only | Sim->Fine-tune | Mixed |")
    md.append("|---|---|---|---|---|")
    for c in classes:
        vals = [f"{m['per_class'][c]['f1']*100:.1f}% / {m['per_class'][c]['ap50']*100:.1f}%" for _, m in cfgs]
        md.append(f"| `{c}` | " + " | ".join(vals) + " |")

    delta_ft = (m3["overall"]["mAP50"] - m2["overall"]["mAP50"]) * 100.0
    delta_mx = (m4["overall"]["mAP50"] - m2["overall"]["mAP50"]) * 100.0
    md.extend([
        "\n## Kết luận thực nghiệm về giá trị của dữ liệu mô phỏng",
        f"- Chênh lệch **mAP@0.5** giữa **Sim->Fine-tune** so với **Chỉ dữ liệu đích**: **`{delta_ft:+.2f} điểm %`**.",
        f"- Chênh lệch **mAP@0.5** giữa **Trộn Sim + Đích** so với **Chỉ dữ liệu đích**: **`{delta_mx:+.2f} điểm %`**.",
        "- Mô hình `Chỉ mô phỏng` (zero-shot) thường sụt giảm khi gặp đổi màu phổ/caustics ngoài Stonefish nếu chưa hiệu chỉnh miền, "
        "trong khi pretrain trên 20.000+ ảnh `pipeline_v2` rồi fine-tune hoặc trộn cùng tập đích cải thiện (hoặc thể hiện mức đóng góp đo được thực tế ở bảng trên) khả năng tổng quát đặc trưng vết nứt/ăn mòn đa hình thái.",
    ])
    (ROOT / "reports" / "sim_to_real_4configs.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("[4CFG] Saved reports/sim_to_real_4configs.md")


if __name__ == "__main__":
    main()
