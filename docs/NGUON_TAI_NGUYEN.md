# Nguồn Tài Nguyên & Công Cụ Tự Sinh (Đợt 1 & Đợt 2)

Tuân thủ nguyên tắc §0.6 (`Không tải model có bản quyền; toàn bộ tài nguyên mới tự sinh bằng code Python trong tools/`):

| Tài nguyên | Script sinh trong `tools/` | Giấy phép / Nguồn gốc | Ghi chú kiểm chứng |
|---|---|---|---|
| Mô hình AUV MOLA (`base.obj`, `frame.obj`, `lightL/R.obj`, `dvl.obj`, `sonar_oculus_rotated.obj`) | Có sẵn trong repo gốc `mola_auv_sim` | MIT / GPL-compatible (MBARI / Stonefish workspace gốc) | Đọc từ `mola_auv_sim/data/mola_auv/` |
| Thư viện mô phỏng Stonefish v1.6 (`E:\stonefish_win\src`) | Mã nguồn Stonefish tag `v1.6` (Patryk Cieślak) | GPL-3.0 (`https://github.com/patrykcieślak/stonefish` / Stonefish 1.6) | Không sửa bất kỳ file nào trong `Library/` hoặc `3rdparty/` |
| Bãi đáy biển độ phân giải cao, rặng san hô/boulders, ống thẳng cơ bản & texture nứt/rỉ Đợt 1 | `tools/generate_assets.py` | Tự sinh 100% (Code trong dự án) | Tạo địa hình + cặp đoạn ống `Train/Val` và `Test` |
| Mạng lưới đường ống nhánh `>= 250 m` (`main`, `branch_t`, `branch_y`, khớp T/Y, vượt chéo 1m, song song 1,2m, nhịp treo `freespan`, lưới cá, đá tảng, phao chỉ thị, heightmap 16-bit) | `tools/gen_pipeline_network.py` | Tự sinh 100% (Procedural NumPy + OBJ/MTL/PNG) | Sinh 74 phân đoạn ống UV + 16-bit bathymetry `+/-1.69 m` |
| 360 biến thể texture 1024px RGBA + normal map khuyết tật (8 nhóm / 24 dòng trường hợp 2B, 3 mức độ), 120 đối tượng gây nhiễu, 30 giá thử nghiệm `defect_gallery` (1.200 khuyết tật) | `tools/gen_defects.py` | Tự sinh 100% (Procedural PIL/NumPy normal & albedo baker) | Xuất `config/network_defects_ground_truth.json`, `config/gallery_defects_ground_truth.json` |
| 5 loài sinh vật biển & mesh LOD0/LOD1/physics (`anchovy`, `snapper`, `grouper`, `flounder`, `jellyfish` — 264 thực thể) | `tools/gen_fish_assets.py` | Tự sinh 100% (Parametric fuselage + fins OBJ + procedural skin PNG) | Xuất `scenarios/network_fish.scn`, `scenarios/network_fish_looks.scn` |
| Bộ ảnh lệch miền quang học ngoài Stonefish (`real_optical_proxy`, 900 ảnh) | `tools/gen_optical_proxy_benchmark.py` | Tự sinh 100% (Analytical ray-cylinder + Jaffe-McGlamery + CMOS noise) | Đánh dấu rõ là `real_optical_proxy` phục vụ 4 cấu hình 5B.4 |
| Kiến trúc & trọng số mạng nơ-ron (`pipe_seg.onnx`, `defect_detector.onnx`) | `ai/train_pipe_seg.py`, `ai/train_defect_detector.py` | Tự thiết kế & huấn luyện từ đầu (from scratch) trên RTX 4070 SUPER | Không tải bất kỳ trọng số huấn luyện sẵn từ bên ngoài |
