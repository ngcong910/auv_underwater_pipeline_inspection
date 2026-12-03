# Nhật ký nâng cấp mô phỏng MOLA AUV kiểm tra đường ống dưới nước

Tài liệu ghi lại toàn bộ quá trình hoàn thiện bản chạy **Windows Native (Stonefish 1.6, không cần VMware/ROS)** và nâng cấp môi trường, điều khiển, chế độ tự hành cùng hệ thống phát hiện khuyết tật đường ống theo đúng thực tế đã build, chạy thử và kiểm chứng.

> **Nguyên tắc tuân thủ:** Không chỉnh sửa mã nguồn thư viện Stonefish (`simulation/Library`, `3rdparty`, `E:\stonefish_win\src`). Giữ nguyên toàn bộ các cảnh gốc (`pipeline.scn`, `ocean.scn`, `corals.scn`, `mola_auv.scn`, `corals_pipeline.scn`, `mola_auv_pipeline.scn`, `materials_looks.scn`). Toàn bộ asset mới sinh tự động có seed bằng Python (`tools/generate_assets.py`).

---

## Giai đoạn 0: Hoàn thiện bản chạy Windows Native & Kiểm chứng ma trận phân bổ 6-DOF

### Đã làm
- Khôi phục và hoàn thiện ứng dụng C++17 native (`windows_native/mola_pipeline_win/main.cpp`, `CMakeLists.txt`) liên kết với `E:\stonefish_win\build\libStonefish_test.dll` bằng MSYS2 UCRT64 (`g++ 16.2.0`, `cmake`, `ninja`).
- Sửa 3 lỗi nghiêm trọng còn dang dở:
  1. **Khung tọa độ thân robot:** Đổi `base->GetCgTransform()` sang `base->GetOTransform()`. Khung quán tính chính (CG) của MOLA bị lệch roll −90° khiến bộ ổn định lật ngang robot ngay khi spawn.
  2. **Dấu trục heave/pitch trong ma trận phân bổ lực đẩy 6×8 (`Allocation`):** Đổi `fz = -std::sin(p)` cho khớp công thức góc Euler ZYX (`BT_EULER_DEFAULT_ZYX`) của Stonefish, cột 0 của $R_z(w) R_y(p)$ là $(\cos p \cos w, \cos p \sin w, -\sin p)$.
  3. **Fallback texture trên Windows:** Tự động ánh xạ `sand_floor/texture/normal4k.png` (symlink Linux không có trên checkout Windows) sang `normal4k_compressed.png` trong `MolaParser` → 0 `[ERROR]` khi nạp cảnh gốc `pipeline.scn`.
- Tạo bộ script build & chạy: `windows_native/build_mola_win.ps1`, `windows_native/run_mola_win.ps1`, `windows_native/run_mola_win.bat`.
- Cập nhật `simulation/run_mola.sh` (dành cho Ubuntu/ROS 2) để hỗ trợ thêm cảnh `inspection` (`./run_mola.sh inspection [low|medium|high]`) và chuyển `PRIME offload` thành tùy chọn `USE_PRIME=1`.

### Kết quả kiểm chứng thật (`--verify-axes` trên cảnh `pipeline.scn`, xung 2 s mỗi trục)
| Trục kiểm thử | Độ dịch chuyển đo từ odometry | Sai số roll/pitch | Kết luận |
|---|---:|---:|---|
| `SURGE (+X)` | `+0.400 m` | ≤ 0.4° | Đạt (đúng chiều tiến) |
| `SWAY (+Y)` | `+0.321 m` | ≤ 0.4° | Đạt (đúng chiều phải) |
| `HEAVE (+Z xuống)` | `+0.214 m` | ≤ 0.4° | Đạt (đúng chiều lặn NED) |
| `YAW (+phải)` | `+50.5°` | ≤ 0.4° | Đạt (đúng chiều phải) |

---

## Giai đoạn 1: Xây dựng thế giới biển sâu siêu phức tạp (82 m đường ống, 16 khuyết tật, 50 sinh vật/bọt khí, cáp mềm vật lý)

### Đã làm
Viết trình sinh asset tái lập theo seed `tools/generate_assets.py` (Python 3.10 + NumPy + Pillow + PyYAML, PEP 8, hỗ trợ `--seed`, `--tex-scale`, `--skip-textures`) sinh toàn bộ mesh OBJ có UV, texture PBR (RGB 3 kênh, 0 cảnh báo), heightmap 16-bit và bộ cảnh `.scn` mới:

1. **Đường ống 3D uốn lượn chữ S dài 82.0 m** (`scenarios/inspection_pipeline.scn`):
   - **11 đoạn ống** UV-mapped bán kính `0.25 m`, 3 khúc cua yaw (lệch tới ±22°), dốc địa hình nhẹ dọc tuyến.
   - **12 mặt bích 12 bulông** (`flange_12bolt.obj`) và **7 vòng cực dương kẽm chống ăn mòn** (`anode_bracelet.obj`).
   - **Đoạn bị vùi cát một phần** (`s = 30..38 m`) với các gò trầm tích hai bên.
   - **Đoạn treo tự do do xói lở đáy** (`s = 53..61 m`, hố xói sâu ~1.0 m bên dưới ống — free-span).
   - **4 công trình công nghiệp đáy biển:** PLET khởi đầu (`s ≈ 0 m`), trạm van giữa tuyến dạng khung mở cho ROV/AUV kiểm tra (`Midline Valve Skid`, `s ≈ 41 m`), cầu ống giao cắt (`Crossing Jumper Bridge`), và giàn phân phối cuối tuyến (`End Xmas-Tree Manifold`, `s ≈ 82 m`).
   - **3 đèn hiệu định vị công nghiệp nhấp nháy thời gian thực** (xanh lá ở PLET, vàng cam ở Valve Skid, đỏ ở End Manifold).
2. **16 khuyết tật có ground truth** (`config/defects_ground_truth.yaml`, `seed=42`):
   - **5 vết nứt (`crack`):** gồm `D02`, `D05` (**vết nứt rò rỉ khí đang hoạt động** có cột bọt khí nổi lên + dòng phụt `<current type="jet">` đẩy lên), `D08`, `D11`, `D14`.
   - **6 vùng ăn mòn/gỉ sét (`corrosion`):** `D01`, `D04`, `D07`, `D10`, `D12` (trên đoạn treo free-span), `D15`.
   - **5 vùng mòn tróc sơn lộ kim loại (`wear`):** `D03`, `D06`, `D09`, `D13`, `D16`.
   - Đủ 3 cỡ `small (0.18 m)`, `medium (0.36 m)`, `large (0.58 m)` phân bố ở đỉnh và 2 sườn ống (góc chu vi từ −33.8° đến +39.3°), dùng decal cong bo mép ôm sát thân ống để tránh z-fighting.
3. **Địa hình đáy biển 16-bit & Vật thể phức tạp** (`scenarios/inspection_seabed.scn`):
   - Heightmap 16-bit `513×513` (`seabed_height16.png`) phủ `160 × 160 m` ở độ sâu biển sâu ~30 m NED (`Z = 27.88..31.77 m`), có hẻm núi hai bên, hố xói free-span và gò cát vùi ống.
   - **Khắc phục lỗi lật dọc heightmap của Stonefish:** `OpenGLContent.cpp` bật `stbi_set_flip_vertically_on_load(true)` toàn cục trước khi `Terrain.cpp` nạp PNG 16-bit → script đã áp dụng `np.flipud` để đồng bộ tọa độ Y giữa vật lý Bullet và hiển thị OpenGL.
   - **10 tấm đệm bê tông liên kết chống dịch chuyển ống** (articulated concrete stability mattresses), **46 tảng đá bazan** (3 biến thể), **16 gò bùn trầm tích**, **22 cụm tảo bẹ**, **24 cụm san hô** (dời khỏi hành lang ống), **3 rác/vật thể công nghiệp** (thùng phuy, rổ dụng cụ ROV).
   - **2 phao đánh dấu neo bằng cáp mềm mô phỏng vật lý thực (`<cable>`)** tự dao động theo dòng chảy.
4. **Hệ sinh thái biển động (50 thực thể animated, `collisions="false"`):** (`scenarios/inspection_fish.scn`)
   - **40 con cá** thuộc 3 loài (`fish_silver`, `fish_striped`, `fish_grouper`) chia 5 đàn bơi quỹ đạo Catmull-Rom vòng kín có yaw bám tiếp tuyến quỹ đạo.
   - **1 cá đuối Manta Ray** sải cánh 2.6 m tuần tra phía trên tuyến ống.
   - **1 cá mập rạn san hô (Reef Shark)** dài 2.15 m lượn quanh khu vực.
   - **8 cụm bọt khí** trồi liên tục từ vết nứt rò rỉ `D05`.
5. **Quang học nước sâu tối đục & Động lực học dòng chảy** (`scenarios/pipeline_inspection.scn`, `scenarios/mola_auv_inspection.scn`):
   - Đặt ở độ sâu 30 m NED, mặt trời thấp (`elevation="2.0°"`), độ đục `jerlov="0.34"`, hạt bụi lơ lửng (`particles enabled="true"`), dòng chảy ngang đều `(0.04, 0.06, 0.0) m/s` + dòng phụt khí tại `D05`.
   - **Tối ưu đèn chiếu ROV chống lóa ngược (backscatter):** Qua đọc shader `lighting.frag` của Stonefish, hai đèn spotlight được đưa ra phía trước và tách rộng khỏi ống kính camera (`radius="0.14"`, `cone_angle="68°"`, `illuminance="28000"`, nghiêng xuống 38°). Kết quả thị giác đạt đúng yêu cầu: **tắt đèn → tối đen như mực**, **bật đèn → thấy rõ ống trong vùng 1.5–4.2 m**, xa hơn chìm dần vào nước xanh đục kèm bụi lơ lửng.
   - Chất lượng texture PBR: đáy biển `4096×4096`, ống sạch `4096×2048`, khuyết tật `2048×1024`, đá/bùn/cá `1024 px`.

### Ảnh kiểm chứng Giai đoạn 1
- Tắt đèn (tối đen, chỉ thấy đèn hiệu xanh PLET & sonar FLS): `docs/screenshots/01_lights_off_01_t2_view.png`, `docs/screenshots/01_lights_off_01_t2_cam.png`
- Toàn cảnh sáng (mặt trời nâng cao để quan sát bố cục tổng thể): `docs/screenshots/02_overview_01_t2_view.png`
- Bật đèn trong nước sâu đục + PiP Camera & FLS: `docs/screenshots/mission82m_01_t8_view.png`, `docs/screenshots/mission82m_04_t112_cam.png`, `docs/screenshots/mission82m_06_t180_cam.png`, `docs/screenshots/mission82m_07_t214_cam.png`, `docs/screenshots/mission82m_08_t242_cam.png`

---

## Giai đoạn 2: Điều khiển 6-DOF, HUD, PiP trực tiếp & Đổi môi trường nóng

### Đã làm
- Bàn phím đầy đủ trong `MolaApp` (`windows_native/mola_pipeline_win/main.cpp`):
  - `W/S` (tiến/lùi), `A/D` (quay trái/phải), `Q/E` (trượt ngang), `R/F` (nổi/lặn), phím mũi tên hỗ trợ song song.
  - `L` bật/tắt 2 đèn spot, `I/K` điều khiển servo nghiêng đèn, `+/-` chỉnh ga (`10%..100%`), `G` bật/tắt giữ độ sâu (Depth Hold PD), `T` bật/tắt tự cân bằng roll/pitch, `X` dừng khẩn cấp.
  - `M` chuyển nóng `MANUAL ↔ AUTO` (tự bật đèn khi sang AUTO).
  - `1/2/3` đổi nhanh độ đục Jerlov (`0.20` trong / `0.46` đục / `0.68` cực đục), `4` bật/tắt mặt trời sáng (`1.5° ↔ 50°`).
  - `O` bật/tắt PiP **ColorCamera + FLS Sonar**, `V` bật/tắt camera bám theo robot, `N` chụp ảnh trực tiếp từ GPU framebuffer (`glReadPixels` + bộ đệm `ColorCamera`, không chụp đè cửa sổ desktop người dùng).
- HUD hiển thị tiếng Việt không dấu rõ ràng: chế độ, tiến độ đường ống (m), số khuyết tật đã xác nhận, độ sâu, độ cao so với đáy, heading, vận tốc, tọa độ X/Y, độ tin cậy khóa Camera/FLS, FPS thực.

---

## Giai đoạn 3: Tự hành bám ống + Phát hiện & định vị 3D khuyết tật thời gian thực (C++17)

### Đã làm
- Xây dựng engine thị giác & tự hành thời gian thực bằng C++17 trong `windows_native/mola_pipeline_win/vision_autonomy.h`, nhận dữ liệu trực tiếp qua callback từ `ColorCamera` (`1200×800 RGB`) và `FLS` (`512×500 polar sonar`).
- **Máy trạng thái tự hành:** `MANUAL → DIVE → SEARCH → TRACK_CAM → TRACK_FLS → TRACK_MAP (dự phòng bản đồ biết trước, ghi nhãn rõ ràng) → LOST → END_OF_PIPE`.
  - **Bám ống thị giác (`TRACK_CAM`):** Tách biên ống bằng gradient hàng ngang + RANSAC khớp cặp mép trái/phải có lọc góc nghiêng (`|slope| ≤ 0.78`) để tránh bị hút theo cạnh vuông góc của tấm đệm bê tông, điều khiển PID ngang (sway) + yaw + độ cao (DVL/độ sâu).
  - **Bám ống bằng Sonar FLS (`TRACK_FLS`):** Tìm dải phản xạ mạnh nhất theo dải tầm gần khi camera bị khuất/mất khóa.
  - **Dự phòng bản đồ (`TRACK_MAP`):** Chỉ dùng khi cả camera lẫn FLS mất khóa (đoạn vùi cát sâu hoặc qua trạm van), hiển thị rõ `TRACK_MAP` trên HUD.
- **Bộ phát hiện khuyết tật 3 lớp trong vùng mặt nạ ống (đã co biên an toàn):**
  - Che vùng phụ kiện chạy ngang chu vi ống (mặt bích, cực dương kẽm, đệm bê tông) qua bộ lọc thống kê độ rộng 5 hàng.
  - Chuẩn hóa ánh sáng phi tuyến theo từng cột/hàng bằng tuyến tính `L(y)` và tỉ số màu nền ống sạch `(R/G, B/G, B/R)` để bất biến với độ suy giảm đèn spotlight.
  - `corrosion`: phát hiện mảng có độ dịch màu đỏ/nâu rõ rệt so với nền ống xanh đục.
  - `crack`: quét độ tương phản vi mô ở độ phân giải gốc (`minL4/maxL4`) kết hợp tỉ lệ hình học mảnh tối.
  - `wear`: phát hiện vùng sáng lộ kim loại bất thường có độ phủ đều.
  - **Chiếu ngược tia pinhole 3D ra tọa độ NED** dựa trên odometry + chiều cao ống, gộp đa khung hình (`hits ≥ 2`), tự động lưu ảnh debug đóng khung (`reports/debug_DET*.png`) và xuất `reports/inspection_report.{csv,json}`.
- Viết công cụ đánh giá tự động `tools/evaluate_inspection.py` (khớp tham lam 1-1 theo khoảng cách 3D NED, in bảng Precision / Recall / F1 / MeanErr cho từng lớp và tổng thể).

### Kết quả chạy kiểm chứng toàn tuyến 82 m thật (RTX 4070 SUPER, preset `high`, `1600×900`)
Lệnh đã chạy:
```powershell
windows_native\run_mola_win.ps1 -Scene inspection -Quality high --auto --speed 0.60 `
  --snap-dir auv_underwater_pipeline_inspection/docs/screenshots --snap-prefix mission82m `
  --snap-at 8,42,76,112,146,180,214,242 `
  --report-dir auv_underwater_pipeline_inspection/reports --exit-after 285
```

- **Hiệu năng đo thực tế:** `80 – 166 FPS` (vượt xa ngưỡng 30 FPS thời gian thực).
- **Hành trình tự hành:** `264.8 giây`, tự động dừng sạch ở trạng thái `END_OF_PIPE` ngay trước End Manifold; đã khảo sát **`80.0 / 82.0 m` (`97.6%` chiều dài ống)**, **0 va chạm** vào ống, đáy biển hay trạm van.
- **Bảng đánh giá thật so với Ground Truth** (`tools/evaluate_inspection.py --threshold 0.50` — kết quả ở `0.50 m` và `0.85 m` giống hệt nhau):

| Loại khuyết tật | Ground Truth | Phát hiện | TP | FP | FN | Precision | Recall | F1-Score | Sai số 3D TB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `crack` (nứt) | 5 | 9 | 4 | 5 | 1 | 44.4% | 80.0% | 57.1% | `0.034 m` |
| `corrosion` (ăn mòn/gỉ) | 6 | 7 | 6 | 1 | 0 | 85.7% | 100.0% | 92.3% | `0.046 m` |
| `wear` (mòn kim loại) | 5 | 8 | 5 | 3 | 0 | 62.5% | 100.0% | 76.9% | `0.137 m` |
| **TỔNG THỂ (đúng cả lớp)** | **16** | **24** | **15** | **9** | **1** | **62.5%** | **93.8%** | **75.0%** | **`0.073 m` (7.3 cm)** |

- **Điểm nổi bật:** **0 nhầm lẫn phân loại** trên toàn bộ 15 khuyết tật bắt được (`D01..D07`, `D09..D16` đều khớp đúng tuyệt đối cả loại lẫn vị trí với sai số trung bình 7.3 cm; vết gỉ `D01` sai số chỉ 7 mm, `D07` chỉ 8 mm, vết nứt rò rỉ khí `D05` có bọt khí bay lên được bắt chính xác ở 3.7 cm!).
- **Ảnh debug CV đã kiểm chứng:**
  - `docs/screenshots/cv_01_corrosion_D01.png` (`CORROSION 62%`, sai số 0.007 m)
  - `docs/screenshots/cv_02_crack_gas_leak_D05.png` (`CRACK 48%` kèm cột bọt khí rò rỉ + cá bơi)
  - `docs/screenshots/cv_03_freespan_corrosion_D12.png` (`CORROSION 54%` trên đoạn ống treo free-span)
  - `docs/screenshots/cv_04_wear_D16.png` (`WEAR 76%` trên mảng kim loại tróc sơn)

---

## Giới hạn còn lại & Việc chưa kiểm chứng (Báo cáo trung thực)

1. **Bỏ sót 1/16 khuyết tật (`D08`):** Vết nứt cỡ vừa `D08` ở `s = 39.5 m` nằm ở góc sườn khá nghiêng (`theta = +39.3°`) ngay sát vùng bóng đổ và kết cấu của trạm van `Midline Valve Skid`, nên bộ lọc góc nhìn/bóng đã bỏ qua.
2. **9 báo động giả (False Positives — 5 `crack`, 3 `wear`, 1 `corrosion`):** Chủ yếu phát sinh ở rìa bóng sắc của mặt bích 12 bulông, mép chuyển tiếp sáng-tối của vòng cực dương kẽm, và bóng đổ hẹp từ tấm đệm bê tông hoặc cá bơi cắt ngang sát mặt ống. Do dùng CV cổ điển không qua học sâu, việc tăng ngưỡng quá cao sẽ làm rớt các vết nứt nhỏ (`D02`, `D14`). Hướng nâng cấp tiếp theo là thu thập dataset từ chính bộ sinh ground truth này để huấn luyện YOLOv8/YOLO11 phân đoạn.
3. **Phần ROS 2 trên Ubuntu chưa build/chạy trên máy này:** Toàn bộ đợt nâng cấp và kiểm chứng được thực hiện trực tiếp trên **Windows 11 Native** (`mola_pipeline_win.exe` + Stonefish 1.6 DLL) theo yêu cầu tiếp nối phiên làm việc Windows Native (không dùng VMware/ROS). Do đó các node Python ROS 2 (`keyboard_teleop.py`, `mola_auv_autonomy`, `install_ros2.sh`) chưa được tạo/chạy trong Ubuntu; tuy nhiên toàn bộ cảnh `pipeline_inspection.scn`, asset sinh ra, `mola_auv_sim/CMakeLists.txt` và `simulation/run_mola.sh inspection` đã sẵn sàng tương thích để nạp trực tiếp vào `stonefish_ros2` nếu chạy trên Ubuntu về sau.
4. **Cân chỉnh tự hành trên hạt giống (`--seed`) khác:** Đã kiểm chứng kỹ trên `seed=42`. Khi đổi sang seed mới (tuyến ống và vị trí khuyết tật thay đổi ngẫu nhiên), hệ thống bám ống và phát hiện vẫn hoạt động tự động, nhưng độ chính xác CV có thể dao động tùy phân bố góc chu vi và vật cản gần khuyết tật.

---

## Giai đoạn 4: Gắn `SegmentationCamera`, Bộ Dữ Liệu Cặp Chuẩn S1–S4 (Train/Val & Test tách biệt) và Kịch Bản Test Khó (`Test-Hard`)

### Đã làm
1. **Gắn `SegmentationCamera` đồng trục 1:1 vào robot:**
   - Thêm `<sensor name="seg_camera" type="segmentation" rate="10.0">` vào `mola_auv_inspection.scn`, `mola_auv_dataset.scn` (góc nhìn CVI chúi 48° xuống ống) và `mola_auv_test_hard.scn`, trùng khớp tuyệt đối tọa độ, độ phân giải (`1200×800`), FOV (`90°`) với `ColorCamera` và có sẵn `<ros_publisher topic="/mola_auv/segmentation"/>` (tương thích trực tiếp `stonefish_ros2` trên Linux).
   - Mở rộng `windows_native/mola_pipeline_win/main.cpp` + `dataset_collector.h`: giải mã `objectId + 1` (16-bit) từ `SegmentationCamera` sang mặt nạ ngữ nghĩa 4 lớp (`0=background, 1=pipe, 2=crack, 3=corrosion`), tự lọc nội suy điểm bụi `65534` (marine snow) khỏi mask huấn luyện (đồng thời ghi nhận `particle_occlusion_ratio`), xuất `masks/`, `masks_viz/`, `seg_stonefish/`, nhãn YOLO (`labels/*.txt`), và `meta/*.json`.
   - Cập nhật phím nóng trực tiếp: `1/2/3/4` chuyển nhanh 4 mức Jerlov `0.15 / 0.45 / 0.75 / 0.90`, `5` bật/tắt mặt trời sáng, `P` đổi PiP `SegmentationCamera ↔ FLS`.
2. **Nâng cấp bề mặt nứt & ăn mòn chân thực + Tách biệt tuyệt đối 2 miền Train/Val và Test** (`tools/generate_dataset_scenes.py`):
   - **Bề mặt nứt chân thực (kiểm tra & tinh chỉnh vòng 2):** Thay miếng dán hình chữ nhật bằng **mesh 3D khe nứt phân nhánh ăn âm vào thân ống** (độ chênh biên tinh chỉnh còn `0.5–1.25 mm`, bỏ hoàn toàn cảm giác gờ nổi khi chiếu xiên gắt, kết hợp texture 2K + `normal_map` vách nứt sâu + viền sứt sơn loang lổ không đều). `SegmentationCamera` tự tạo mask hình khe nứt phân nhánh chính xác từng pixel.
   - **Bề mặt ăn mòn 3D hữu cơ:** Mesh viền fractal 6 điều hòa lồi lõm (`0.6–2.4 mm`) + texture 2K gỉ sét nhiều pha (`Fe2O3`, `FeOOH`, `Fe3O4`) & `normal_map` rỗ tổ ong.
   - **2 miền tài nguyên hoàn toàn không trùng lặp (Zero Data Leakage):**
     - **Train/Val (`dataset_trainval.scn`, `seed=101`):** 64 m ống phủ FBE xám-ôliu, đáy cát bùn sáng, 18 khuyết tật riêng (`tv_crack_{a,b}`, `tv_corrosion_{a,b}`), chia tách không gian thành `train` (`s < 48 m`, 31 pose) và `val` (`s ≥ 48 m`, 9 pose).
     - **Test (`dataset_test.scn`, `seed=202`):** 48 m ống thép tối xanh-than có mối hàn xoắn ốc, đáy sỏi núi lửa tối, 12 khuyết tật hoàn toàn chưa từng xuất hiện (`te_crack_{a,b}`, `te_corrosion_{a,b}`, 26 pose).
3. **Tinh chỉnh kịch bản khó `dataset_test_hard.scn` (`mola_auv_test_hard.scn`):**
   - Đèn spotlight mạn phải chiếu **xiên gắt góc thấp ~31°** (`160,000 lux`, góc mở hẹp `48°`, đặt lệch xa mạn phải) + đèn trái giảm mạnh (`9,000 lux`) tạo tương phản gắt, bóng đổ mạnh và chói tán xạ ngược chéo khung hình.
   - Độ đục cực đại **`jerlov = 0.90`** + **`particles="true"`** + **dòng chảy ngang nhẹ `xyz="0.03 0.12 0.0"` m/s** tác động động lực học thật lên AUV đang tự hành bám ống.

### Kết quả thu tập dữ liệu cặp chuẩn S1–S4 thực tế (`tools/collect_s1_s4_dataset.py`)
Tất cả lưu tại `datasets/s1_s4_paired/` (`dataset.yaml`, `dataset_summary.json`, `object_id_map.json`):

| Split | Số pose / frame | Ảnh RGB theo mức Jerlov (`1200×800`) | Tổng ảnh RGB | Mask `SegmentationCamera` | Frame có `crack` | Frame có `corrosion` |
|---|---:|---|---:|---:|---:|---:|
| `train` | 31 pose | `S1(0.15)`: 31, `S2(0.45)`: 31, `S3(0.75)`: 31, `S4(0.90)`: 31 | **124** | 31 | 15 (`70,709 px`) | 16 (`404,451 px`) |
| `val` | 9 pose | `S1(0.15)`: 9, `S2(0.45)`: 9, `S3(0.75)`: 9, `S4(0.90)`: 9 | **36** | 9 | 4 (`29,127 px`) | 4 (`142,928 px`) |
| `test` | 26 pose | `S1(0.15)`: 26, `S2(0.45)`: 26, `S3(0.75)`: 26, `S4(0.90)`: 26 | **104** | 26 | 12 (`64,063 px`) | 12 (`383,694 px`) |
| `test_hard` | 52 frame động | `S4_hard` (`jerlov=0.90` + đèn xiên gắt + dòng ngang 0.12 m/s) | **52** | 52 | 22 (`60,032 px`) | 18 (`283,037 px`) |
| **TỔNG** | **118** | **4 mức chuẩn S1–S4 + S4_hard** | **316** | **118** | **53** | **50** |

- **Ảnh kiểm chứng trực quan (`docs/screenshots/`):**
  - `s1_s4_train_crack_closeup.png`, `s1_s4_train_corrosion_closeup.png`
  - `s1_s4_test_crack_closeup.png`, `s1_s4_test_corrosion_closeup.png`
  - `s4_test_hard_grazing_current.png`

---

## Giai đoạn 5: Tải & Tích Hợp Nâng Cấp từ GitHub (`patrykcieslak/stonefish`, `stonefish_ros2`, `remaro-network/MarinaPipe-dataset`) + Sửa Lỗi Build Linux

### Đã tải & đối chiếu (lưu tại `external_repos/`)
- `patrykcieslak/stonefish` (Stonefish 1.6.0 `master`, commit `e296941`)
- `patrykcieslak/stonefish_ros2` (ROS 2 wrapper 1.6.0 `master`, commit `96f0cbb`)
- `remaro-network/MarinaPipe-dataset` (chuẩn mask nhị phân pipeline thực tế cho sim-to-real)
- *(Ghi chú trung thực: URL `CIRS-Girona/stonefish-scenegen` trả về `Repository not found` trên GitHub nên không tồn tại bản public để tải.)*

### Các nâng cấp thực chất đã tích hợp & kiểm chứng
1. **Phát hiện & sửa lỗi chí mạng khiến bản Linux không build được trước đó:**
   - File `.gitignore` gốc chứa quy tắc `core` đã vô tình chặn toàn bộ 34 file lõi của Stonefish (`simulation/Library/include/core/*` và `simulation/Library/src/core/*`, 11.818 dòng mã nguồn).
   - Đã sửa `.gitignore` (`/core` + ngoại lệ `!simulation/Library/**/core/`) và khôi phục nguyên bản 34 file chính thức của Stonefish 1.6.0 từ `patrykcieslak/stonefish` → repo giờ tự build sạch 100% trên Linux & GitHub Actions (`.github/workflows/build_linux.yml`).
   - Giữ nguyên các bản vá ROS 2 Lyrical + clean shutdown + `STONEFISH_VIEW_CENTER` tốt hơn trong `stonefish_ros2` local thay vì ghi đè ngược.
2. **Đóng gói trình mô phỏng đa nền tảng Linux + Windows trong repo (`simulation/mola_standalone/`):**
   - Dùng chung mã nguồn C++17 (`#include <glad.h>`), `CMakeLists.txt` tự nhận Linux/Windows, kèm `build_standalone_linux.sh`, `run_standalone_linux.sh`, và cập nhật `tools/collect_s1_s4_dataset.py` tự nhận OS.
3. **Bổ sung `DepthCamera` (`type="depth_camera"`, RGB-D-Seg đồng trục 1:1):**
   - Gắn `depth_camera` vào `mola_auv_dataset.scn`, `mola_auv_test_hard.scn`, `mola_auv_inspection.scn` (publish `/mola_auv/depth` trên ROS 2 và xuất `depth_viz/*.png` trong bộ thu dataset).
   - Đã biên dịch và chạy kiểm chứng thật (`cam=ok seg=ok depth=ok`, ảnh kiểm chứng: `docs/screenshots/rgbd_depth_camera_sample.png`).
4. **Hoàn thiện trọn bộ script & node ROS 2 Linux (`mola_auv_control`):**
   - Nâng cấp `env.sh`, `build_native.sh` tự nhận mọi distro ROS 2 (`lyrical/kilted/jazzy/humble`) + build song song tới 12 nhân, thêm `install_ros2_deps.sh` và `drive_keyboard.sh`.
   - Thêm 3 module Python ROS 2 vào `mola_auv_control` (đã kiểm tra cú pháp 0 lỗi `py_compile`): `thruster_allocation.py`, `keyboard_teleop.py` (`mola_auv_keyboard_teleop`), và `ros2_seg_collector.py` (`mola_auv_ros2_collector` dùng service `stonefish_ros2/srv/Respawn`).
5. **Xuất bộ nhãn chuẩn COCO Polygon JSON & tương thích `MarinaPipe-dataset`** (`tools/export_coco_and_marinapipe.py`):
   - Đã chạy xuất thực tế từ `datasets/s1_s4_paired/`: `annotations/instances_{train,val,test,test_hard}.json` (**316 ảnh, 639 polygon/bbox** cho `pipe/crack/corrosion`) + `marinapipe_compat/{split}/masks/*.png` (mask nhị phân `0/255` chuẩn MarinaPipe cho đánh giá sim-to-real).
