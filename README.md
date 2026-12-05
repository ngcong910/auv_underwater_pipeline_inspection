# MOLA AUV — Mô phỏng Kiểm Tra Đường Ống Biển Sâu & Tạo Bộ Dữ Liệu S1–S4 (Stonefish 1.6)

Dự án mô phỏng tàu lặn tự hành **MOLA AUV / ROV** kiểm tra đường ống dầu khí dưới biển sâu trên **Stonefish 1.6** (hỗ trợ cả **Ubuntu Linux — Bản đóng sẵn / Standalone / ROS 2** và **Windows Native**, đạt **80–166 FPS** trên RTX 4070 SUPER ở thiết lập `high`).

> Tài liệu chi tiết: [README_INSPECTION.md](README_INSPECTION.md) · Nhật ký nâng cấp & kiểm chứng thật: [CHANGELOG_NANG_CAP.md](CHANGELOG_NANG_CAP.md) · Hướng dẫn gói Linux: [packaging/linux/README_LINUX.md](packaging/linux/README_LINUX.md)

---

## Tải bản đóng sẵn cho Ubuntu (Giải nén là chạy)

Không cần biên dịch, không cần cài ROS 2, không cần Blender. Tải gói `.tar.gz` mới nhất (Ubuntu 24.04 `x86_64`, kèm sẵn **robot trắng 8 thruster không tay kẹp** làm mặc định và **AI ONNX v3**) tại trang **[GitHub Releases](https://github.com/ngcong910/auv_underwater_pipeline_inspection/releases)**:

```bash
# 1) Cài 3 thư viện runtime hệ thống (chỉ cần 1 lần)
sudo apt-get update && sudo apt-get install -y libsdl2-2.0-0 libfreetype6 libgomp1

# 2) Giải nén gói đã tải từ Releases
tar -xzf mola-auv-sim-*.tar.gz && cd mola-auv-sim-*

# 3) Kiểm tra môi trường và chạy (mặc định mở mạng ống 292,7 m, tuyến ống đơn 500 m hoặc rạn san hô mới reef2 với robot trắng 8 thruster)
./run.sh --check && ./run.sh network high
./run.sh pipe500 high             # Tuyến ống đơn dài 500 m (100 đoạn × 5 m, 480 khuyết tật, 3 đoạn vùi + 3 hố free-span, 80 cá)
./run.sh reef2 high               # Rạn san hô mới (dốc 33°, 2.500 cụm san hô, 127 cá, ống cong 164 m, tia nắng)
```

- **Yêu cầu máy:** Ubuntu 24.04 LTS (`x86_64`), card đồ hoạ hỗ trợ **OpenGL ≥ 4.3** (nếu dùng card NVIDIA cần cài sẵn driver NVIDIA). Trên laptop hai card (Intel/AMD + NVIDIA), chạy bằng card rời với `USE_PRIME=1 ./run.sh network high`.
- **Card 2–4 GB VRAM (ví dụ GTX 1650 4 GB):** dùng mức `minimal` (`./run.sh network minimal` ~`0,72 GB` VRAM, `./run.sh inspection minimal` ~`0,40 GB` VRAM — số đo trên Windows / RTX 4070 SUPER, xem bảng VRAM ở mục 4 bên dưới).
- **Chọn robot & bật AI v3:** `./run.sh network high --auto --detector ai` (tự nối `defect_detector_v3.onnx`); chuyển sang robot ROV có tay kẹp bằng `./run.sh network_rov high` (`ROBOT=rov`), hoặc quay về robot MOLA gốc bằng `./run.sh network_mola high` (`ROBOT=mola`).
- **Không bao gồm trong gói đóng sẵn:** ROS 2, công cụ huấn luyện AI (`ai/train_*.py`), checkpoint `.pt`, và bộ dữ liệu ảnh S1–S4 / `pipeline_v2`.

---

## 1. Hình ảnh kiểm chứng thực tế

### Nâng cấp Đợt 2: Mạng đường ống 292.7 m, 1.200 khuyết tật, 4 mức độ đục + bão bùn & 264 cá va chạm vật lý
| Mạng ống 292.7 m (ngã T/Y, song song, cầu vượt) | 8 nhóm / 24 tình huống khuyết tật (360 mạng + 1.200 gallery) |
|---|---|
| ![Network 3D Overview](docs/screenshots/stage1_aerial_overview_3d.png) | ![Defect Types Grid](docs/screenshots/stage2_defect_types_grid.png) |

| Ma trận độ đục (Trong → Đục vừa → Đục nặng → Bão bùn) | Đàn 264 cá (5 loài) hướng sáng + va chạm vật lý thật |
|---|---|
| ![Turbidity Matrix](docs/screenshots/stage3_turbidity_8matrix.png) | ![Fish Swarm](docs/screenshots/stage4_fish_light_swarm.png) |

| Chế độ Camera Bay Tự Do (`V` + `WASD`/`Space`/`Shift` + Kéo chuột) + Mini-Map 2D | Bản đồ 2D toàn tuyến mạng đường ống 292.71 m |
|---|---|
| ![Free Cam HUD](docs/screenshots/freecam_smoke_01_t4_view.png) | ![Network Topdown Map](docs/screenshots/stage1_network_topdown_map.png) |

### Toàn cảnh biển sâu 82 m & Tự hành bám ống + PiP Camera/FLS
| Toàn cảnh tuyến ống 82 m (ánh sáng cao) | Biển sâu tối đục + Đèn Spotlight + PiP Cam/FLS |
|---|---|
| ![Overview 82m](docs/screenshots/02_overview_01_t2_view.png) | ![Mission 82m Deep-Sea](docs/screenshots/mission82m_01_t8_view.png) |

| Tắt đèn (biển sâu tối đen, chỉ thấy đèn hiệu & FLS) | Phát hiện vết nứt rò khí `D05` có cột bọt khí & cá bơi |
|---|---|
| ![Lights Off](docs/screenshots/01_lights_off_01_t2_view.png) | ![Gas Leak Crack D05](docs/screenshots/cv_02_crack_gas_leak_D05.png) |

### Bộ ảnh cặp chuẩn S1–S4 (`jerlov = 0.15, 0.45, 0.75, 0.90` + `particles`) & `SegmentationCamera`
| Train/Val — Vết nứt 3D (S1–S4 + Mask 1:1) | Test (miền tách biệt) — Vết nứt 3D (S1–S4 + Mask 1:1) |
|---|---|
| ![Train Crack S1-S4](docs/screenshots/s1_s4_train_crack_closeup.png) | ![Test Crack S1-S4](docs/screenshots/s1_s4_test_crack_closeup.png) |

| Test-Hard (Đèn chiếu xiên gắt 31° + Jerlov 0.90 + Dòng ngang 0.12 m/s) | Bản đồ độ sâu đồng trục `DepthCamera` (1:1 với RGB & SegCam) |
|---|---|
| ![Test Hard Grazing Current](docs/screenshots/s4_test_hard_grazing_current.png) | ![Depth Camera Sample](docs/screenshots/rgbd_depth_camera_sample.png) |

---

## 2. Kết quả kiểm chứng tự hành toàn tuyến 82 m

Chạy tự hành hoàn toàn (`--auto`) trên cảnh [pipeline_inspection.scn](simulation/mbari_vehicles_sim/stonefish_ws/src/MOLA_AUV/mola_auv_sim/scenarios/pipeline_inspection.scn) (đường ống 82 m uốn chữ S, đoạn vùi cát, đoạn treo free-span 1 m, 16 khuyết tật có đáp án, 4 công trình, 3 đèn hiệu nhấp nháy, 2 phao cáp mềm vật lý `<cable>`, 50 cá/cá đuối/cá mập/bọt khí):
- **Tiến độ khảo sát:** `80.0 / 82.0 m` (`97.6%`), thời gian `264.8 s`, **0 va chạm**, tự dừng tại `END_OF_PIPE`.
- **Chấm điểm bởi** [tools/evaluate_inspection.py](tools/evaluate_inspection.py) ở ngưỡng khớp 3D NED `0.50 m`:

| Loại khuyết tật | Ground Truth | Phát hiện | TP | FP | FN | Precision | Recall | F1-Score | Sai số 3D TB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `crack` (nứt) | 5 | 9 | 4 | 5 | 1 | 44.4% | 80.0% | 57.1% | `0.034 m` |
| `corrosion` (ăn mòn/gỉ) | 6 | 7 | 6 | 1 | 0 | 85.7% | 100.0% | 92.3% | `0.046 m` |
| `wear` (mòn kim loại) | 5 | 8 | 5 | 3 | 0 | 62.5% | 100.0% | 76.9% | `0.137 m` |
| **TỔNG THỂ (đúng cả lớp)** | **16** | **24** | **15** | **9** | **1** | **62.5%** | **93.8%** | **75.0%** | **`0.073 m` (7.3 cm)** |

---

## 3. Bộ dữ liệu cặp chuẩn S1–S4 (Train/Val & Test tách biệt hoàn toàn)

- **Zero Data Leakage:** Hai bộ texture + `normal_map` PBR và mesh 3D khe nứt/ăn mòn sinh hoàn toàn độc lập bởi [tools/generate_dataset_scenes.py](tools/generate_dataset_scenes.py) (`seed=101` cho Train/Val, `seed=202` cho Test).
- **Đa cảm biến đồng trục 1:1:** `ColorCamera` (`1200×800`) + `SegmentationCamera` (nhãn `0=bg, 1=pipe, 2=crack, 3=corrosion`) + `DepthCamera` (`depth_camera`).
- **Tập ảnh đã kiểm chứng** (`316` ảnh RGB + `118` mask + nhãn YOLO + COCO Polygon JSON trong [datasets/s1_s4_paired/annotations/](datasets/s1_s4_paired/annotations/)):

| Split | Pose / Frame | Mức độ đục (`jerlov` + `particles=true`) | Tổng ảnh RGB | Mask `SegCam` | COCO Annotations |
|---|---:|---|---:|---:|---:|
| `train` | 31 pose | `S1(0.15)`, `S2(0.45)`, `S3(0.75)`, `S4(0.90)` | 124 | 31 | 272 |
| `val` | 9 pose | `S1(0.15)`, `S2(0.45)`, `S3(0.75)`, `S4(0.90)` | 36 | 9 | 68 |
| `test` | 26 pose | `S1(0.15)`, `S2(0.45)`, `S3(0.75)`, `S4(0.90)` | 104 | 26 | 200 |
| `test_hard` | 52 frame động | `S4_hard` (`jerlov=0.90` + đèn xiên gắt 31° + dòng ngang `0.12 m/s`) | 52 | 52 | 99 |

*(Ảnh PNG thô trong `datasets/s1_s4_paired/{train,val,test,test_hard}` được loại khỏi git để repo nhẹ; chạy lại `python3 tools/collect_s1_s4_dataset.py` trên Linux hoặc Windows sẽ tự thu lại trọn bộ.)*

---

## 4. Hướng dẫn cài đặt & chạy nhanh trên Ubuntu Linux

### Cách A — Chạy Standalone Linux (không cần cài ROS 2, có đầy đủ mạng 292.7 m, 264 cá, Camera Bay Tự Do & AUTO)
```bash
git clone https://github.com/ngcong910/auv_underwater_pipeline_inspection.git
cd auv_underwater_pipeline_inspection/simulation
chmod +x *.sh
./install_ros2_deps.sh
./build_standalone_linux.sh     # Tự build Stonefish 1.6 + mola_pipeline_sim + tự sinh mesh/texture Đợt 2

# 1) Mở mạng đường ống 292.7 m (mặc định MANUAL 6-DOF; bấm V để bay camera tự do, M để bật AUTO):
./run_standalone_linux.sh network high

# 2) Mở mạng đường ống 292.7 m ở chế độ Tự hành + Camera bay tự do quan sát:
./run_standalone_linux.sh network high --auto --free-cam --speed 0.75

# 3) Mở phòng trưng bày 1.200 khuyết tật (bay tự do WASD):
./run_standalone_linux.sh gallery high --free-cam

# 4) Mở cảnh tuyến ống đơn 82 m (bản gốc Đợt 1):
./run_standalone_linux.sh inspection high --seg-pip
```

> **Lưu ý về ONNX AI trên Linux:** `build_standalone_linux.sh` tự biên dịch sạch ngay cả khi máy chưa cài ONNX Runtime C++ SDK (tự fallback sang Classic CV). Nếu muốn bật AI ONNX (`--detector ai --pipe-tracker ai`), tải `onnxruntime-linux-x64` rồi chạy `ONNXRUNTIME_ROOT=/path/to/onnxruntime ./build_standalone_linux.sh`.

### Cách B — Chạy cùng ROS 2 (`stonefish_ros2` + `mola_auv_control`)
```bash
cd auv_underwater_pipeline_inspection/simulation
INSTALL_ROS2=1 ./install_ros2_deps.sh   # bỏ qua nếu máy đã có ROS 2
./build_native.sh

# Terminal 1: chạy mô phỏng (publish /mola_auv/camera, /mola_auv/segmentation, /mola_auv/depth, /mola_auv/fls)
./run_mola.sh inspection high           # hoặc: trainval | test | test_hard | pipeline | ocean

# Terminal 2: điều khiển bàn phím W/A/S/D trên ROS 2
./drive_keyboard.sh
```

### Robot mặc định: Robot trắng 8 thruster (không tay kẹp)

Mọi cảnh mô phỏng (`network`, `inspection`, `reef`, `reef2`, `gallery`, `trainval`, `test`, `test_hard`, `pipeline`, `ocean`) mặc định mở **robot trắng 8 thruster không tay kẹp** (vỏ hiển thị dựng bằng Blender theo bố cục robot thật của nhóm: thân giữa + 4 thruster đứng ở giữa hai bên + 4 thruster ngang chéo 45° ở bốn góc + camera và hai đèn LED ở mũi, script `tools/gen_robot_white_blender.py`). Ở giai đoạn hiện tại (chỉ thay phần nhìn), khối vật lý, 8 actuator thruster, đèn, camera và sonar giữ nguyên như MOLA nên điều khiển và tự hành không đổi; mũi vỏ nằm hoàn toàn phía sau camera nên ảnh camera và mặt nạ phân vùng (`*_seg.png`) sạch 100%, dùng trực tiếp cho cả các cảnh thu dataset.

| Góc chéo trước (cảnh `inspection`, nước trong) | Góc trên (bố cục 4 thruster đứng + 4 góc chéo 45°) |
|---|---|
| ![Robot trắng góc chéo trước](docs/screenshots/robot_white_sim_front34.png) | ![Robot trắng góc trên](docs/screenshots/robot_white_sim_top.png) |

```bash
./run_standalone_linux.sh network high          # robot trắng 8 thruster (mặc định)
./run_standalone_linux.sh network_rov high      # robot ROV có hai tay kẹp (hoặc ROBOT=rov)
./run_standalone_linux.sh network_mola high     # robot MOLA gốc (hoặc ROBOT=mola)
ROBOT=mola ./run_standalone_linux.sh network high
```

Trên Windows (`windows_native\run_mola_win.ps1` và `MO_CUA_SO_3D_MOLA.bat`), quy tắc chọn robot giống hệt (`-Scene network` mở robot trắng; `-Scene network_rov` hoặc `$env:ROBOT="rov"` mở ROV có tay; `-Scene network_mola` hoặc `$env:ROBOT="mola"` mở MOLA gốc).

### Máy yếu / card ít VRAM

Tham số chất lượng (đối số thứ hai của `run_standalone_linux.sh`, hoặc `-Quality` của `run_mola_win.ps1`) nhận `minimal | low | medium | high`. Mức `minimal` dành cho card 1–2 GB VRAM: cửa sổ `1024×576`, tắt bóng đổ / AO / SSR / khử răng cưa, 60 cá, tự bật bỏ qua `<look>` không dùng (`--tex-lazy 1`), dùng chung texture trùng đường dẫn (`--tex-dedup 1`), nén texture màu sRGB S3TC (`--tex-compress 1`), và giới hạn cạnh tối đa `1024 px` (`--tex-max 1024`). Camera màu trên robot (`1200×800`), sonar FLS và vật lý giữ nguyên nên tự hành và AI hoạt động giống mức `high`.

```bash
./run_standalone_linux.sh inspection minimal                       # nhẹ nhất: ống đơn 82 m (~0,40 GB VRAM)
./run_standalone_linux.sh network minimal                          # mạng 292.7 m, 60 cá (~0,72 GB VRAM)
./run_standalone_linux.sh network minimal --tex-compress 2         # nén thêm normal map (~0,51 GB VRAM)
./run_standalone_linux.sh network minimal --window 800x450 --fish 20 --no-pip   # giảm thêm
```

Các cờ dòng lệnh giảm VRAM tùy chọn (mặc định tắt ở `high/medium/low` để giữ nguyên hành vi cũ; dùng được trên cả Windows và Linux):
- `--tex-compress 0|1|2`: `0` tắt, `1` nén texture màu sRGB (DXT1/DXT5), `2` nén cả normal map.
- `--tex-max <pixel>`: giới hạn cạnh lớn nhất của texture (ví dụ `1024` hoặc `512`; `0` không giới hạn).
- `--tex-lazy 0|1`: `1` chỉ nạp texture của các `<look>` thực sự có vật thể dùng trong cảnh.
- `--tex-dedup 0|1`: `1` dùng chung một texture GPU khi nhiều `<look>` trỏ tới cùng đường dẫn file.

Bộ nhớ card đo thật (Windows 11, RTX 4070 SUPER, `--auto --fish-seed 42`, đo bằng bộ đếm `Dedicated Usage` của riêng tiến trình):

| Cảnh | Mức | Cấu hình | VRAM đỉnh | Khung hình/giây (TB 20s cuối) |
|---|---|---|---:|---:|
| `network` (292,7 m) | `high` | Mặc định (`compress=0, max=0, lazy=0, dedup=0`) | `2.041,8 MB` | `165,5` |
| `network` (292,7 m) | `high` | `--tex-lazy 1 --tex-dedup 1` | `1.584,4 MB` | `162,5` |
| `network` (292,7 m) | `high` | `--tex-compress 1` | `1.473,0 MB` | `163,2` |
| `network` (292,7 m) | `minimal` | Mặc định mới (`compress=1, max=1024, lazy=1, dedup=1`) | **`720,6 MB`** | **`232,2`** |
| `network` (292,7 m) | `minimal` | `--tex-compress 2` (`max=1024, lazy=1, dedup=1`) | **`509,8 MB`** | `110,8` |
| `inspection` (82 m) | `minimal` | Trước tối ưu (`compress=0, max=0, lazy=0, dedup=0`) | `1.105,5 MB` | `240,0` |
| `inspection` (82 m) | `minimal` | Mặc định mới (`compress=1, max=1024, lazy=1, dedup=1`) | **`403,9 MB`** | **`237,2`** |
| `inspection` (82 m) | `minimal` | `--tex-compress 2` (`max=1024, lazy=1, dedup=1`) | **`386,3 MB`** | **`240,0`** |

- Card phải hỗ trợ **OpenGL 4.3** trở lên (yêu cầu của Stonefish). Chưa thử trên card rời 2 GB hay card tích hợp thật; các con số trên là số đo trên RTX 4070 SUPER.
- AI ONNX (`--detector ai`) chạy trên **CPU** ở luồng riêng, không dùng VRAM.
- Trên Windows: `MO_CUA_SO_3D_MOLA.bat` có sẵn mục `[5]` (`~0,40 GB`) và `[6]` (`~0,72 GB`) cho máy yếu.

### Phím điều khiển trong trình mô phỏng Standalone (Linux & Windows)
| Phím | Chức năng |
|---|---|
| `V` | Chuyển đổi **Camera BÁM ROBOT ↔ BAY TỰ DO** |
| **Khi BÁM ROBOT (`MANUAL`)**: `W/S`, `A/D`, `Q/E`, `R/F` | Lái AUV 6-DOF: tiến/lùi, xoay trái/phải, trượt ngang, lặn/nổi |
| **Khi BAY TỰ DO (`V` / `--free-cam`)**: `W/A/S/D` (hoặc mũi tên) | Bay camera 60 FPS tới/lui/trái/phải theo hướng nhìn |
| **Khi BAY TỰ DO**: `Space`/`R`/`E` · `F`/`C`/`Q` · `Shift` | Bay lên · Bay xuống · Giữ `Shift` bay nhanh x3.5 |
| **Chuột** | Kéo **chuột trái** hoặc **chuột phải** xoay góc nhìn · Cuộn chuột zoom |
| `M` · `J` | Chuyển **MANUAL ↔ AUTO** · Chuyển bộ phát hiện **Classic ↔ AI-ONNX ↔ Both** |
| `1 / 2 / 3 / 4` · `5` | Đổi độ đục (**Trong / Đục vừa / Đục nặng / Bão bùn**) · Bật/tắt mặt trời sáng |
| `L` · `B` · `I / K` | Bật/tắt đèn spotlight · Đổi mức sáng · Nghiêng servo đèn |
| `P` · `O` · `N` · `Esc` | Bật/tắt PiP `SegCam` (đã tắt khung Sonar đỏ FLS mặc định để gọn giao diện và tiết kiệm VRAM) · Ẩn/hiện PiP · Chụp ảnh GPU · Thoát |

---

## 5. Cấu trúc chính
- `simulation/mola_standalone/` — Ứng dụng C++17 đa nền tảng (Linux + Windows): điều khiển 6-DOF, tự hành CV, phát hiện khuyết tật 3D, thu cặp S1–S4 + `SegmentationCamera` + `DepthCamera`
- `simulation/mbari_vehicles_sim/.../mola_auv_sim/scenarios/` — Toàn bộ cảnh `.scn` gốc (giữ nguyên) + các cảnh mới (`pipeline_inspection`, `dataset_trainval`, `dataset_test`, `dataset_test_hard`)
- `simulation/mbari_vehicles_sim/.../mola_auv_control/` — Các node ROS 2 Python (`thruster_allocation.py`, `keyboard_teleop.py`, `ros2_seg_collector.py`)
- `tools/` — Sinh địa hình/mesh/texture theo seed (`generate_assets.py`, `generate_dataset_scenes.py`), thu dữ liệu S1–S4 (`collect_s1_s4_dataset.py`), xuất COCO/MarinaPipe (`export_coco_and_marinapipe.py`), chấm điểm (`evaluate_inspection.py`)
- `.github/workflows/build_linux.yml` — GitHub Actions tự động biên dịch kiểm chứng Stonefish 1.6 + `mola_pipeline_sim` trên Ubuntu 24.04
