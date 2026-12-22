# Mô phỏng MOLA AUV Kiểm Tra Đường Ống Biển Sâu (Windows Native — Stonefish 1.6)

Dự án nâng cấp mô phỏng tàu lặn tự hành **MOLA AUV** kiểm tra đường ống dầu khí đáy biển trên **Stonefish 1.6 chạy trực tiếp (native) trên Windows** (không cần VMware hay ROS), tận dụng GPU để đạt **80 – 166 FPS** ở thiết lập đồ họa `high`.

---

## 1. Tính năng nổi bật

- **Môi trường biển sâu 30 m cực kỳ phức tạp (tái lập theo `--seed`):**
  - Đường ống 3D dài **82 m** uốn chữ S (11 đoạn UV-mapped, 12 mặt bích 12 bulông, 7 cực dương kẽm, 3 khúc cua tới ±22°, đoạn **vùi cát**, đoạn **treo free-span** trên hố xói 1 m).
  - **16 khuyết tật có đáp án (ground truth):** 5 vết nứt (trong đó `D05` có **rò rỉ khí nổi bọt + dòng phụt jet**), 6 mảng ăn mòn/gỉ sét, 5 vùng mòn tróc sơn.
  - Địa hình đáy biển **heightmap 16-bit** `160×160 m`, 4 công trình công nghiệp (PLET, trạm van ROV mở nóc, cầu ống jumper, giàn cuối tuyến), 3 đèn hiệu nhấp nháy, 10 đệm bê tông, 46 đá bazan, 16 gò bùn, 22 cụm tảo bẹ, 24 cụm san hô, **2 phao neo bằng cáp mềm vật lý (`<cable>`)**, dòng chảy ngang.
  - **50 thực thể chuyển động:** 40 cá thuộc 3 loài (5 đàn), 1 cá đuối Manta Ray 2.6 m, 1 cá mập rạn san hô 2.15 m, 8 cụm bọt khí nổi lên.
  - Quang học biển sâu chân thực: nước đục + bụi lơ lửng (*marine snow*), **tắt đèn tối đen**, **bật 2 đèn spotlight thấy rõ ống trong vùng 1.5 – 4.2 m**.
- **Điều khiển 6-DOF mượt mà & PiP trực tiếp:** lái tự do bằng `W/A/S/D/Q/E/R/F`, giữ độ sâu, cân bằng góc, chỉnh góc nghiêng đèn, đổi nhanh độ đục/ánh sáng mặt trời, hiển thị song song **ColorCamera + Sonar FLS** ngay trên màn hình.
- **Chế độ tự hành (AUTO) & Thị giác máy tính phát hiện khuyết tật thời gian thực (C++17):**
  - Tự lặn, bám đường ống theo thứ tự ưu tiên **Camera (RANSAC 2 mép) → Sonar FLS → Bản đồ waypoint dự phòng (`TRACK_MAP`)**, giữ độ cao an toàn và tự dừng tại `END_OF_PIPE`.
  - Tự khoanh vùng, phân loại 3 dạng khuyết tật (`crack`, `corrosion`, `wear`), chiếu ngược ra tọa độ **3D NED**, xuất ảnh debug và báo cáo `CSV / JSON`.
  - Đã kiểm chứng toàn tuyến 82 m: đi hết **97.6%** đường ống (`80/82 m`), **0 va chạm**, bắt trúng **15/16 khuyết tật (Recall 93.8%, Precision 62.5%, F1 75.0%, sai số vị trí 3D trung bình 7.3 cm, 0 nhầm lớp)**.

---

## 2. Yêu cầu hệ thống & Cấu trúc thư mục

- **Hệ thống đã kiểm chứng:** Windows 11, GPU NVIDIA RTX 4070 SUPER (OpenGL ≥ 4.3), 48 GB RAM, MSYS2 UCRT64 (`g++`, `cmake`, `ninja`), Python 3.10 (`numpy`, `pillow`, `pyyaml`), thư viện Stonefish 1.6 build sẵn tại `E:\stonefish_win\build\libStonefish_test.dll`.
- **Hiệu năng đo thực tế:** `80 – 166 FPS` ở `1600×900`, preset `high`. Máy yếu hơn dùng preset `medium` hoặc `low`.

```text
project1/
├── windows_native/
│   ├── build_mola_win.ps1                # Biên dịch mola_pipeline_win.exe
│   ├── run_mola_win.ps1 / .bat           # Chạy mô phỏng nhanh trên Windows
│   └── mola_pipeline_win/
│       ├── CMakeLists.txt
│       ├── main.cpp                      # Ứng dụng Stonefish, điều khiển, HUD, PiP, tự hành
│       └── vision_autonomy.h             # RANSAC bám ống, FLS, phát hiện & định vị 3D khuyết tật
└── auv_underwater_pipeline_inspection/
    ├── README_INSPECTION.md              # Tài liệu này
    ├── CHANGELOG_NANG_CAP.md             # Nhật ký nâng cấp & kết quả kiểm chứng thật
    ├── config/
    │   ├── defects_ground_truth.yaml     # Tọa độ NED & nhãn đáp án 16 khuyết tật
    │   ├── pipeline_waypoints.yaml/.csv  # Tâm tuyến đường ống 82 m (cho dự phòng & đánh giá)
    │   └── autonomy.yaml                 # Tham số tự hành & phát hiện khuyết tật
    ├── tools/
    │   ├── generate_assets.py            # Sinh toàn bộ mesh, texture 4K, heightmap, file .scn
    │   └── evaluate_inspection.py        # Chấm điểm báo cáo so với ground truth (3D NED)
    ├── reports/                          # Báo cáo CSV/JSON & ảnh debug sau mỗi lần chạy AUTO
    ├── docs/screenshots/                 # Ảnh chụp minh chứng các giai đoạn
    └── simulation/mbari_vehicles_sim/stonefish_ws/src/MOLA_AUV/mola_auv_sim/
        ├── scenarios/
        │   ├── pipeline_inspection.scn   # Cảnh chính nâng cấp (giữ nguyên các cảnh gốc)
        │   ├── inspection_{looks,seabed,pipeline,fish}.scn
        │   └── mola_auv_inspection.scn
        └── data/{pipeline,seabed_extra,fish}/{mesh,texture}/
```

---

## 3. Biên dịch và Khởi chạy nhanh

### Biên dịch ứng dụng C++ Windows Native
```powershell
powershell -ExecutionPolicy Bypass -File windows_native\build_mola_win.ps1
```
File thực thi tạo tại `windows_native\mola_pipeline_win\build\mola_pipeline_win.exe`.

### Các lệnh chạy thường dùng
1. **Lái tự do (MANUAL) trong cảnh biển sâu 82 m mới (mặc định `high`):**
   ```powershell
   windows_native\run_mola_win.bat
   ```
2. **Chạy ngay chế độ TỰ ĐỘNG (AUTO) kiểm tra toàn bộ 82 m ống và xuất báo cáo:**
   ```powershell
   windows_native\run_mola_win.ps1 -Scene inspection -Quality high --auto --speed 0.55
   ```
3. **Chạy trên máy cấu hình thấp hơn (`low` hoặc `medium`):**
   ```powershell
   windows_native\run_mola_win.ps1 -Scene inspection -Quality medium
   ```
4. **Mở lại các cảnh gốc chưa chỉnh sửa (`pipeline` hoặc `ocean`):**
   ```powershell
   windows_native\run_mola_win.ps1 -Scene pipeline -Quality high
   ```
5. **Kiểm tra nhanh trạng thái tắt đèn vs bật đèn / toàn cảnh sáng:**
   ```powershell
   # Tắt đèn trong nước sâu tối đen
   windows_native\run_mola_win.ps1 -Scene inspection -Quality high --lights-off
   # Mặt trời lên cao để ngắm toàn cảnh đường ống, công trình và đàn cá
   windows_native\run_mola_win.ps1 -Scene inspection -Quality high --sun-elev 50 --jerlov 0.18
   ```
6. **Chạy trên Ubuntu + ROS 2 (khi có `stonefish_ros2`):**
   ```bash
   cd auv_underwater_pipeline_inspection/simulation
   ./run_mola.sh inspection high
   ```

### Các cờ dòng lệnh hỗ trợ thêm (`mola_pipeline_win.exe`)
| Cờ | Ý nghĩa |
|---|---|
| `--auto` | Bắt đầu luôn ở chế độ tự hành `AUTO` (tự bật đèn) |
| `--speed <m/s>` | Tốc độ hành trình chế độ `AUTO` (mặc định `0.30`; tốc độ tối đa đo được khoảng `0.37`) |
| `--lights-off` / `--lights-on` | Ép tắt hoặc bật đèn lúc khởi động |
| `--no-pip` | Ẩn khung PiP Camera + FLS khi mở |
| `--no-optical-fx` | Tắt lớp sương và hạt vẽ bằng CPU lên ảnh camera (mặc định bật) |
| `--jerlov <0..1>` | Ghi đè độ đục nước (`0.0` cực trong → `1.0` cực đục) |
| `--sun-elev <độ>` | Ghi đè góc cao mặt trời (`1.5` biển sâu tối, `50` toàn cảnh sáng) |
| `--verify-axes` | Chạy bài kiểm tra xung 2 s cho từng trục Surge/Sway/Heave/Yaw |
| `--demo` | Chạy kịch bản biểu diễn di chuyển ngắn |
| `--report-dir <thư mục>` | Nơi lưu `inspection_report.{csv,json}` và `debug_DET*.png` |
| `--snap-dir <dir> --snap-prefix <p> --snap-at <t1,t2,...>` | Tự động chụp trực tiếp từ GPU (viewport + camera + CV) tại các mốc thời gian (giây) |
| `--exit-after <giây>` | Tự lưu báo cáo và thoát sạch sau số giây chỉ định |

---

## 4. Bảng phím điều khiển trong cửa sổ mô phỏng

| Phím | Chức năng |
|---|---|
| **W / S** (hoặc **↑ / ↓**) | Tiến / lùi (Surge) |
| **A / D** (hoặc **← / →**) | Quay trái / phải (Yaw) |
| **Q / E** | Trượt ngang trái / phải (Sway) |
| **R / F** | Nổi lên / lặn xuống (Heave — NED) |
| **M** | Chuyển chế độ **MANUAL ↔ AUTO** (tự bám ống + phát hiện khuyết tật) |
| **L** | Bật / tắt cả 2 đèn spotlight |
| **I / K** | Nghiêng góc 2 đèn lên / xuống (servo) |
| **+ / −** | Tăng / giảm mức ga (`10% → 100%`) |
| **G** | Bật / tắt giữ độ sâu tự động (Depth Hold) |
| **T** | Bật / tắt tự cân bằng roll / pitch |
| **X** | Dừng khẩn cấp (ngắt lực đẩy cả 8 động cơ) |
| **1 / 2 / 3** | Đổi nhanh độ đục nước: Trong (`0.20`) / Đục (`0.46`) / Cực đục (`0.68`) |
| **4** | Chuyển nhanh ánh sáng mặt trời: Biển sâu tối (`1.5°`) ↔ Toàn cảnh sáng (`50°`) |
| **V** | Bật / tắt camera 3D tự bám theo robot (tắt để xoay camera tự do bằng chuột) |
| **O** | Bật / tắt khung PiP **ColorCamera + Sonar FLS** góc phải màn hình |
| **N** | Chụp ngay 3 ảnh (`_view`, `_cam`, `_cv`) trực tiếp từ GPU |
| **Esc** | Lưu báo cáo (nếu đang chạy kiểm tra) và thoát an toàn |

### Chiều dấu ma trận lực đẩy 6-DOF đã kiểm chứng (hệ tọa độ NED)
- `Surge (+X)`: tiến về mũi robot (`+0.400 m` sau 2 s).
- `Sway (+Y)`: trượt sang mạn phải (`+0.321 m` sau 2 s).
- `Heave (+Z)`: lặn sâu xuống đáy (`+0.214 m` sau 2 s).
- `Yaw (+)`: quay mũi sang phải (`+50.5°` sau 2 s).

---

## 5. Sinh lại thế giới với Seed mới & Đánh giá kết quả phát hiện

### Sinh lại địa hình, tuyến ống, khuyết tật và đàn cá với seed bất kỳ
```powershell
C:\Users\admin\AppData\Local\Programs\Python\Python310\python.exe `
  auv_underwater_pipeline_inspection\tools\generate_assets.py --seed 123
```
- Thêm `--skip-textures` nếu chỉ muốn đổi hình học/vị trí khuyết tật/đàn cá mà không render lại bộ texture 4K (chạy trong ~3 giây).
- Thêm `--tex-scale 0.5` nếu muốn giảm kích thước texture xuống một nửa cho máy có VRAM thấp.
- File đáp án mới được ghi tự động vào `auv_underwater_pipeline_inspection/config/defects_ground_truth.yaml`.

### Chấm điểm báo cáo phát hiện khuyết tật so với Ground Truth
Sau khi chạy chế độ `--auto` (hoặc nhấn `M` cho robot đi hết tuyến ống), chạy lệnh:
```powershell
C:\Users\admin\AppData\Local\Programs\Python\Python310\python.exe `
  auv_underwater_pipeline_inspection\tools\evaluate_inspection.py `
  --gt auv_underwater_pipeline_inspection\config\defects_ground_truth.yaml `
  --report auv_underwater_pipeline_inspection\reports\inspection_report.json `
  --threshold 0.50
```
Script sẽ so khớp 1-1 theo tọa độ 3D NED (ngưỡng mặc định `0.50 m`) và in bảng **Precision / Recall / F1 / Sai số trung bình** cho từng loại (`crack`, `corrosion`, `wear`), danh sách từng khuyết tật khớp được và các khuyết tật bị bỏ sót.

---

## 6. Thư viện ảnh minh chứng (`docs/screenshots/`)

- **Tắt đèn (biển sâu tối đen):** `01_lights_off_01_t2_view.png`, `01_lights_off_01_t2_cam.png`
- **Toàn cảnh 3D (ánh sáng cao):** `02_overview_01_t2_view.png`
- **Hành trình tự hành 82 m (viewport + camera + PiP FLS):** `mission82m_01_t8_{view,cam}.png` → `mission82m_08_t242_{view,cam}.png`
- **Ảnh debug bộ phát hiện CV 3 lớp:**
  - `cv_01_corrosion_D01.png` — Vùng ăn mòn `D01` (sai số 3D 0.007 m)
  - `cv_02_crack_gas_leak_D05.png` — Vết nứt rò rỉ khí `D05` có cột bọt khí nổi lên
  - `cv_03_freespan_corrosion_D12.png` — Ăn mòn `D12` trên đoạn ống treo free-span
  - `cv_04_wear_D16.png` — Vùng mòn lộ kim loại `D16`
