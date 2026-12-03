# PROMPT CHO ANTIGRAVITY: Nâng cấp mô phỏng AUV kiểm tra đường ống dưới nước

> Dán toàn bộ file này vào Antigravity (agent mode). Làm **theo từng giai đoạn**, mỗi giai đoạn phải build + chạy thử + chụp ảnh màn hình rồi mới sang giai đoạn sau.

---

## 0. Vai trò và mục tiêu

Bạn là kỹ sư robot dưới nước (ROS 2 + Stonefish + Python/C++). Nhiệm vụ: nâng cấp dự án mô phỏng **MOLA AUV kiểm tra đường ống** có sẵn trong repo này thành một bản demo hoàn chỉnh gồm:

1. **Đường ống dài hơn** (nhiều đoạn, có mặt bích nối, có đoạn hơi cong, có đoạn bị vùi cát).
2. **Khuyết tật trên ống:** vết **nứt**, vết **mòn / ăn mòn kim loại (gỉ sét)**, có vị trí ghi lại làm "đáp án" (ground truth).
3. **Cá bơi** quanh khu vực đường ống.
4. **Môi trường tối và đục:** nước đục, nhiều **bụi lơ lửng / bùn**; bật đèn robot lên **vẫn chỉ thấy mờ mờ** ở tầm gần.
5. **Điều khiển bằng bàn phím W/A/S/D** (kèm phím lên/xuống, bật/tắt đèn).
6. **Cài đặt ROS 2** (nếu máy chưa có) và toàn bộ dependency.
7. **Chế độ tự động:** robot tự lặn xuống, tự bám theo đường ống, tự phát hiện và ghi lại vị trí khuyết tật.

---

## 1. Hiện trạng dự án (đọc kỹ trước khi sửa)

Repo: `auv_underwater_pipeline_inspection/` (git, 1 commit). Mọi thứ nằm trong `simulation/`.

| Thành phần | Đường dẫn / giá trị |
|---|---|
| Thư viện mô phỏng | Stonefish **1.6.0** (mã nguồn tại `simulation/`, cài vào `simulation/install`) |
| ROS wrapper | `simulation/mbari_vehicles_sim/stonefish_ws/src/thirdparty/stonefish_ros2` (1.6.0) |
| Gói robot | `.../stonefish_ws/src/MOLA_AUV/mola_auv_sim` (cảnh, mesh, texture) và `mola_auv_control` (node Python) |
| Cảnh đường ống hiện tại | `mola_auv_sim/scenarios/pipeline.scn`, gồm `corals_pipeline.scn` + `mola_auv_pipeline.scn` + `materials_looks.scn` |
| Ống hiện tại | 1 hình trụ tĩnh, dài 10 m, bán kính 0.25 m, tâm (6, 0, 7.65) NED, đáy cát ở z = 8.0 |
| Robot spawn | (0, 0, 6.8) NED |
| Môi trường đã kiểm chứng trước đây (máy cũ) | Ubuntu 26.04.1, **ROS 2 Lyrical**, Python 3.14, GCC 15.2, NVIDIA GTX 1650 (PRIME offload, X11) |
| **Máy mục tiêu lần này (máy mới)** | **NVIDIA RTX 4070 SUPER (12 GB VRAM)**, Intel i5-12600K (10 nhân / 16 luồng), **48 GB RAM**, Ubuntu cài **dual boot** song song Windows (phân vùng mới, cài mới hoàn toàn) |
| Script | `build_native.sh`, `run_mola.sh [pipeline\|ocean]`, `drive_mola.sh` / `drive_mola.py`, `env.sh` |
| ROS env | `ROS_DOMAIN_ID=87`, `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` |
| Ghi chú build | GCC 15 cần cờ `-DCMAKE_CXX_FLAGS=-include algorithm` (đã có trong `build_native.sh`) |

Đọc thêm: `simulation/NATIVE_SETUP.txt`, tài liệu Stonefish trong `simulation/docs/*.rst` (đặc biệt `environment.rst`, `animated.rst`, `materials.rst`, `actuators.rst`, `sensors.rst`).

### Robot MOLA AUV (file `mola_auv_pipeline.scn`)
- **8 động cơ đẩy** dạng vectored: `ThrusterLFU, LFD, RFU, RFD, LBU, LBD, RBU, RBD`, setpoint chuẩn hóa [-1, 1].
- **2 đèn spot** `Light_L`, `Light_R` (8500 lux, góc 40°, 5600 K), bật/tắt bằng service `std_srvs/SetBool`: `/mola_auv/lights/left`, `/mola_auv/lights/right`.
- **2 servo nghiêng đèn**: topic `std_msgs/Float64` `/mola_auv/servo/lightL`, `/mola_auv/servo/lightR`.

### Các topic ROS có sẵn
| Topic | Kiểu | Ghi chú |
|---|---|---|
| `/mola_auv/controller/thruster_setpoints_sim` | `std_msgs/Float64MultiArray` (8 phần tử) | **Lệnh động cơ (đầu vào)** |
| `/mola_auv/controller/thruster_state` | trạng thái động cơ | |
| `/mola_auv/navigator/odometry` | `nav_msgs/Odometry` | ground truth, 10 Hz |
| `/mola_auv/navigator/dvl`, `/mola_auv/navigator/altitude` | DVL + độ cao so với đáy | 5 Hz |
| `/mola_auv/navigator/imu` | IMU | 10 Hz |
| `/mola_auv/navigator/pressure` | áp suất | 1 Hz |
| `/mola_auv/camera/image_color` | `sensor_msgs/Image` 1200×800 | camera trước, FOV 90° |
| `/mola_auv/fls` | sonar quét trước (FLS) | 130°×20°, 0.5–20 m |

### Ma trận phân bổ lực đẩy có sẵn
`mola_auv_control/mola_auv_joy_teleop.py` đã có hàm `build_allocation_matrix()`: ma trận 6×8, giả nghịch đảo có trọng số theo khối lượng và quán tính (m = 29.637 kg, Ixx = 0.668, Iyy = 2.359, Izz = 2.478). Hàm này nhận lệnh `[surge, sway, heave, roll, pitch, yaw]` và trả về 8 setpoint. **Tái sử dụng** ma trận này (tách ra module dùng chung `thruster_allocation.py`), không tự viết lại từ đầu.

> ⚠️ **Dấu (chiều) lệnh chưa chắc chắn:** `drive_mola.py` gửi `-0.3` cho cả 8 động cơ để đi tới. Trước khi làm điều khiển, hãy **kiểm chứng bằng odometry** chiều của surge, heave và yaw sau ma trận phân bổ (gửi xung 2 s, đo độ dịch chuyển), rồi ghi kết quả vào README.

---

## 2. Quy tắc bắt buộc

1. **Không sửa mã nguồn thư viện Stonefish** (`simulation/Library`, `3rdparty`). Chỉ thêm hoặc sửa file cảnh (`.scn`), asset, gói ROS và script.
2. **Giữ nguyên** các cảnh gốc `ocean.scn`, `corals.scn`, `mola_auv.scn` và cảnh `pipeline.scn` cũ. Cảnh mới đặt tên **`pipeline_inspection.scn`**, kèm các file include riêng.
3. Mọi asset (mesh, texture) **tự sinh bằng script Python** trong repo (`tools/generate_assets.py`), để chạy lại được. Không tải asset có bản quyền không rõ ràng.
4. Máy có **RTX 4070 SUPER + 48 GB RAM**, nên được phép làm cảnh chi tiết hơn: texture tới **4096 px** cho ống và đáy (2048 px cho cá/đá), **20–40 con cá**, render chất lượng **`high`** ở độ phân giải cửa sổ **1920×1080**. Vẫn phải đảm bảo mô phỏng chạy **thời gian thực** (ít nhất 30 FPS khi hiển thị) và đo FPS thật để báo cáo. Nếu chậm thì giảm theo thứ tự: số cá → kích thước texture → chất lượng render. Giữ tham số chất lượng trong file cấu hình hoặc tham số của `run_mola.sh`, để vẫn chạy được trên máy yếu (preset `low`/`medium`).
5. Tọa độ dùng **NED** (z hướng xuống). Đáy cát hiện ở z = 8.0.
6. Mỗi giai đoạn phải: build sạch → chạy thử → **chụp ảnh màn hình / ảnh camera** lưu vào `docs/screenshots/` → ghi lại vào `CHANGELOG_NANG_CAP.md` những gì **đã kiểm chứng** và những gì **chưa**. Không được báo "xong" nếu chưa chạy thật.
7. Code Python theo PEP 8, có docstring, tham số đặt trong file YAML (`config/*.yaml`), không hard-code.

---

## 3. Giai đoạn 0: Cài đặt ROS 2 và môi trường

Đây là máy Ubuntu **mới cài** (dual boot), nên coi như chưa có gì:

1. **Driver NVIDIA:** cài driver độc quyền khuyến nghị (`ubuntu-drivers autoinstall` hoặc chọn bản `nvidia-driver-5xx` mới nhất hỗ trợ RTX 40-series). Nếu Secure Boot bật, phải enroll MOK khi khởi động lại; ghi rõ bước này cho người dùng làm tay, vì agent không thể tự nhập mật khẩu MOK.
2. Kiểm tra máy: `lsb_release -a`, `nvidia-smi`, `glxinfo -B` (phải thấy renderer **NVIDIA GeForce RTX 4070 SUPER** và OpenGL ≥ 4.3, **không** được là llvmpipe/Mesa).
3. **Lấy mã nguồn:** clone repo hoặc chép thư mục `auv_underwater_pipeline_inspection/` sang ổ Ubuntu (đặt ở thư mục home, **không** chạy trực tiếp trên phân vùng NTFS của Windows). Các thư mục `build/`, `install/`, `log/` không đi theo repo nên phải build lại từ đầu.
4. **Bỏ PRIME offload:** đây là máy bàn, màn hình cắm thẳng vào RTX 4070 SUPER, nên các biến `__NV_PRIME_RENDER_OFFLOAD` và `__GLX_VENDOR_LIBRARY_NAME` trong `run_mola.sh` là không cần. Chuyển chúng thành tùy chọn (chỉ bật khi đặt biến `USE_PRIME=1`), mặc định tắt. Kiểm tra cả trường hợp phiên đăng nhập là Wayland: nếu cửa sổ SDL lỗi thì giữ `SDL_VIDEODRIVER=x11` (chạy qua Xwayland) hoặc đăng nhập phiên "Ubuntu on Xorg".
5. **Build song song nhiều hơn:** máy có 16 luồng và 48 GB RAM, nên tăng số job build trong `build_native.sh` từ 4 lên **12** (đặt thành biến `JOBS`, mặc định = `nproc` nhưng tối đa 12).
6. Nếu **đã có** `/opt/ros/lyrical`: dùng luôn. Nếu **chưa có** ROS 2: cài bản ROS 2 phù hợp với phiên bản Ubuntu theo hướng dẫn chính thức docs.ros.org (Ubuntu 26.04 → Lyrical; Ubuntu 24.04 → Jazzy). Viết thành script **`install_ros2.sh`** (idempotent, chạy lại không lỗi), gồm:
   - repo ROS 2, `ros-<distro>-desktop`, `python3-colcon-common-extensions`, `python3-rosdep`, `ros-<distro>-cv-bridge`, `ros-<distro>-vision-opencv`, `ros-<distro>-joy` (tùy chọn);
   - thư viện cho Stonefish: `libglm-dev libsdl2-dev libfreetype6-dev`;
   - Python: `numpy opencv-python scipy pyyaml` (ưu tiên gói apt `python3-*` nếu có).
7. Nếu distro khác Lyrical: sửa `env.sh` và `build_native.sh` để **tự nhận distro** (biến `ROS_DISTRO` hoặc dò `/opt/ros/*`), thay vì hard-code `lyrical`.
8. Chạy `./build_native.sh` và `./run_mola.sh pipeline` để xác nhận bản gốc vẫn chạy **trước khi** sửa gì khác.

**Tiêu chí xong:** cảnh `pipeline` gốc chạy, `ros2 topic list` thấy đủ các topic ở mục 1.

---

## 4. Giai đoạn 1: Đường ống dài, khuyết tật, cá, môi trường tối đục

### 4.1 Đường ống dài
- Script `tools/generate_assets.py` sinh mesh OBJ **có UV** cho các đoạn ống (Stonefish `type="cylinder"` không gắn texture đẹp được, nên dùng `type="model"` với mesh tự sinh):
  - Tổng chiều dài **≥ 60 m** (gợi ý 8–10 đoạn, mỗi đoạn 6–8 m), bán kính 0.25 m.
  - **Mặt bích** (flange) ở mỗi mối nối (vành trụ bán kính 0.32 m, dày 0.08 m).
  - Có **1–2 đoạn đổi hướng nhẹ** (lệch 10–20° theo yaw) để bài bám ống không quá dễ.
  - Có **1 đoạn bị vùi một phần** trong cát (đặt thấp hơn, hoặc thêm gò cát che).
- Đáy cát hiện tại có thể nhỏ hơn 60 m: kiểm tra kích thước mesh `sand_floor`; nếu cần thì lát nhiều tấm hoặc tăng `scale`, và **dời san hô** ra khỏi hành lang ống.

### 4.2 Khuyết tật (nứt, mòn, gỉ)
- Sinh texture bằng Python (numpy + Pillow), mỗi loại có **albedo + normal map**:
  - `pipe_clean`: thép sơn phủ bị bám bẩn nhẹ, `metalness` cao, `roughness` khoảng 0.5.
  - `pipe_corrosion`: mảng gỉ nâu đỏ loang lổ, rỗ bề mặt, `roughness` cao, `metalness` thấp hơn.
  - `pipe_crack`: vết nứt dài dạng đường gấp khúc tối màu, có normal map tạo rãnh lõm.
  - `pipe_wear`: vùng mòn kim loại (sơn bong, lộ kim loại sáng, có vết xước).
- Cách đặt khuyết tật: dùng **miếng dán (decal)**, tức một mảnh mesh cong mỏng ôm theo mặt ống, cách bề mặt khoảng 2–3 mm, mang texture khuyết tật. Hoặc dùng các đoạn ống có texture khuyết tật riêng. Chọn cách nào hiển thị ổn định hơn (không bị z-fighting).
- **Tối thiểu:** 4 vết nứt, 4 vùng ăn mòn/gỉ, 3 vùng mòn, có cả kích thước nhỏ (khoảng 10 cm) lẫn lớn (khoảng 50 cm), ở nhiều góc trên chu vi ống (trên đỉnh, hai bên sườn).
- Xuất file **ground truth** `config/defects_ground_truth.yaml`: `id`, `type` (crack/corrosion/wear), vị trí tâm (NED), độ dài dọc ống, góc trên chu vi, kích thước.
- Script sinh phải có **seed cố định** để kết quả lặp lại được, và có tùy chọn đổi seed để tạo biến thể.

### 4.3 Cá
- Sinh 2–3 mesh cá low-poly (thân hình thoi + vây đuôi, khoảng 300–800 tam giác) và texture đơn giản (vảy bạc, cá sọc).
- Đặt bằng **animated body** của Stonefish (xem `docs/animated.rst`):
  ```xml
  <animated name="Fish01" type="model" collisions="false">
      <visual><mesh filename="fish/mesh/fish_a.obj" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
      <material name="Neutral"/>
      <look name="fish_silver"/>
      <trajectory type="catmull-rom" playback="repeat">
          <keypoint time="0.0"  xyz="..." rpy="..."/>
          ...
      </trajectory>
  </animated>
  ```
- **20–40 con**, chia thành **3–5 đàn** (đàn nhỏ bám gần ống, đàn lớn bơi xa hơn ở tầng nước trên). Quỹ đạo vòng kín quanh ống, cao độ khác nhau, tốc độ 0.3–0.8 m/s, **hướng đầu cá (yaw) khớp với hướng bơi**. Sinh keypoint bằng script, không viết tay.
- `collisions="false"` để cá không cản robot. Cá phải hiện trong **camera** của robot (vision sensor dùng mesh visual).

### 4.4 Môi trường tối, đục, nhiều bụi/bùn
- Trong `<ocean>` của cảnh mới:
  - `<water density="1031.0" jerlov="..."/>`: tăng độ đục (0.0 = Jerlov I, nước rất trong; 1.0 = Jerlov 9C, nước ven bờ rất đục). Thử các giá trị 0.6 / 0.75 / 0.9.
  - `<particles enabled="true"/>`: bụi lơ lửng (marine snow).
  - Thêm **dòng chảy nhẹ** (`uniform`, khoảng 0.05–0.15 m/s) cho cảnh thật hơn. Đặt thành tham số có thể tắt.
- Làm tối: hạ ánh sáng mặt trời (`<sun azimuth=".." elevation=".."/>`, thử elevation thấp, gần 0 hoặc âm nếu engine cho phép). **Đọc mã nguồn Stonefish** (phần Atmosphere/Ocean trong `Library/src`) để biết tham số nào thực sự làm tối cảnh; có thể kết hợp đặt toàn bộ cảnh ở **độ sâu lớn hơn** (ví dụ đáy ở 30–50 m) nếu engine mô phỏng suy giảm ánh sáng theo độ sâu.
- Thêm **bùn/trầm tích**: các gò/mảng bùn tối màu trên đáy (mesh dẹt có normal map), vài mảng phủ một phần lên ống; rải đá/mảnh vụn nhỏ.
- **Mục tiêu thị giác** (bắt buộc chụp ảnh chứng minh, ảnh từ camera robot `/mola_auv/camera/image_color`):
  1. **Tắt đèn:** gần như đen, chỉ lờ mờ.
  2. **Bật đèn:** thấy ống trong khoảng **1.5–3 m**, ở xa vẫn chìm trong màu xanh đục; thấy rõ chùm sáng tán xạ và hạt bụi bay trước camera.
  3. Vết nứt và gỉ **nhìn được nhưng không quá rõ** khi ở gần 1–2 m.
- Nếu đèn mặc định 8500 lux quá sáng hoặc quá tối, chỉnh `illuminance` / `cone_angle` **trong file cảnh mới** (không sửa file robot gốc; tạo bản sao `mola_auv_inspection.scn`). Đèn nên **bật sẵn khi khởi động** hoặc bật bằng phím.

### 4.5 File mới cần tạo
```
mola_auv_sim/scenarios/pipeline_inspection.scn       # cảnh chính mới
mola_auv_sim/scenarios/inspection_pipeline.scn       # các đoạn ống + mặt bích + khuyết tật (sinh tự động)
mola_auv_sim/scenarios/inspection_fish.scn           # cá (sinh tự động)
mola_auv_sim/scenarios/inspection_seabed.scn         # đáy, bùn, đá, san hô đã dời
mola_auv_sim/scenarios/inspection_looks.scn          # look/material mới
mola_auv_sim/scenarios/mola_auv_inspection.scn       # bản sao robot (spawn mới, đèn chỉnh)
mola_auv_sim/data/pipeline/{mesh,texture}/...
mola_auv_sim/data/fish/{mesh,texture}/...
mola_auv_sim/data/seabed_extra/{mesh,texture}/...
tools/generate_assets.py
config/defects_ground_truth.yaml
```
Sửa `run_mola.sh` để nhận thêm tham số `inspection` (giữ nguyên `pipeline` và `ocean`). Kiểm tra `CMakeLists.txt` của `mola_auv_sim` có install đủ thư mục `data/` và `scenarios/` mới.

**Tiêu chí xong:** `./run_mola.sh inspection` mở được cảnh, ống ≥ 60 m, thấy cá bơi, thấy khuyết tật khi lại gần, ảnh "tắt đèn" và "bật đèn" đúng như mục tiêu thị giác.

---

## 5. Giai đoạn 2: Điều khiển bàn phím W/A/S/D

Tạo node mới `mola_auv_control/keyboard_teleop.py` (entry point `mola_auv_keyboard_teleop` trong `setup.py`):

| Phím | Chức năng |
|---|---|
| **W / S** | tiến / lùi (surge) |
| **A / D** | quay trái / phải (yaw) |
| **Q / E** | trượt ngang trái / phải (sway) |
| **R / F** (hoặc Space / C) | nổi lên / lặn xuống (heave) |
| **L** | bật/tắt cả 2 đèn (gọi service SetBool) |
| **I / K** | nghiêng đèn lên/xuống (servo) |
| **+ / -** | tăng/giảm mức ga (0.1 → 1.0) |
| **M** | chuyển MANUAL ↔ AUTO |
| **X** hoặc **Space dài** | dừng khẩn cấp (gửi 0 cho cả 8 động cơ) |
| **H** | in bảng trợ giúp |
| **Ctrl+C** | thoát an toàn (luôn gửi lệnh 0 trước khi thoát) |

Yêu cầu:
- Đọc phím trực tiếp từ terminal (raw mode bằng `termios`/`tty`, không cần cửa sổ). Hỗ trợ **giữ phím** = chạy liên tục; **nhả phím** quá 0.3 s thì lệnh trục đó về 0 (watchdog).
- Lệnh `[surge, sway, heave, roll, pitch, yaw]` đi qua **ma trận phân bổ dùng chung** (mục 1) → 8 setpoint, giới hạn trong [-1, 1], publish ở 20 Hz lên `/mola_auv/controller/thruster_setpoints_sim`.
- Có **tùy chọn giữ độ sâu** (depth hold PID dùng `/mola_auv/navigator/pressure` hoặc odometry z) khi không nhấn R/F, để robot không tự nổi hoặc chìm.
- In trạng thái 1 dòng: chế độ, mức ga, độ sâu, độ cao so với đáy, heading, đèn ON/OFF.
- Khi ở chế độ AUTO, node bàn phím **không** publish lệnh động cơ (tránh hai node tranh nhau). Chế độ được chia sẻ qua topic `/mola_auv/mode` (`std_msgs/String`), hoặc dùng một node `mode_mux` làm bộ chọn lệnh.
- Viết `drive_keyboard.sh` (giống `drive_mola.sh`) để chạy nhanh.

**Tiêu chí xong:** lái robot đi dọc ống bằng W/A/S/D được, đèn bật/tắt bằng L, dừng khẩn cấp hoạt động, ghi vào README chiều dấu đã kiểm chứng.

---

## 6. Giai đoạn 3: Chế độ tự động (bám ống + phát hiện khuyết tật)

Tạo gói hoặc module mới, ví dụ `mola_auv_autonomy`, gồm các node:

### 6.1 `pipeline_follower` (điều khiển)
- **Máy trạng thái:** `IDLE → DIVE → SEARCH → APPROACH → TRACK → END_OF_PIPE → RETURN/SURFACE`, cộng thêm `LOST` (mất ống thì quay lại tìm).
- **Giữ độ cao so với đáy/ống** khoảng 1.0–1.5 m (PID dùng DVL altitude và/hoặc áp suất), **giữ heading** (PID yaw), **tốc độ tiến** khoảng 0.2–0.3 m/s (chậm để camera kịp nhìn trong nước đục).
- Đầu vào vị trí ống, theo thứ tự ưu tiên:
  1. **Thị giác (camera):** OpenCV, tăng tương phản (CLAHE), phát hiện 2 mép ống (Canny + Hough hoặc fit đường thẳng) → sai lệch ngang và góc lệch.
  2. **Sonar FLS:** ống là vật phản xạ mạnh, dài, thẳng → ước lượng hướng ống ở tầm xa khi camera chưa thấy.
  3. **Dự phòng demo:** đi theo waypoint lấy từ hình học ống đã biết (đọc từ file sinh asset). Chế độ này **phải ghi rõ là "dùng bản đồ biết trước"**, không được trình bày như phát hiện thật.
- Kết hợp các nguồn: có camera thì dùng camera; mất camera thì dùng sonar; mất cả hai quá N giây thì chuyển `LOST`.
- Tham số PID và ngưỡng trong `config/autonomy.yaml`.
- Tự bật đèn khi bắt đầu AUTO.

### 6.2 `defect_detector` (phát hiện khuyết tật)
- Nhận ảnh camera; chỉ xử lý vùng ảnh nằm trên ống (mask từ bước phát hiện mép ống).
- Bản đầu tiên dùng **OpenCV cổ điển** (chưa cần AI):
  - **Gỉ/ăn mòn:** vùng màu nâu đỏ/cam trong không gian HSV/Lab, sau khi cân bằng màu bù cho nước xanh.
  - **Nứt:** đường mảnh, tối, dài (morphology black-hat + lọc theo tỉ lệ dài/rộng).
  - **Mòn:** vùng sáng/lộ kim loại bất thường so với nền ống.
- Mỗi phát hiện: chiếu ra **vị trí NED** (dùng odometry + hình học camera, giả định khoảng cách tới ống từ altitude/DVL), gộp các phát hiện trùng nhau qua nhiều khung hình.
- Publish `/mola_auv/inspection/detections` và ảnh debug `/mola_auv/inspection/debug_image` (vẽ khung và nhãn).
- Lưu ảnh chụp mỗi khuyết tật + file `reports/inspection_<timestamp>.csv/json`.
- Script `tools/evaluate_inspection.py`: so phát hiện với `defects_ground_truth.yaml` (ngưỡng khớp khoảng 0.5 m) → **precision, recall, sai số vị trí** cho từng loại. In bảng kết quả **thật**, kể cả khi kết quả thấp.
- (Tùy chọn, làm sau cùng) Script ghi dataset ảnh có nhãn từ ground truth, để sau này huấn luyện YOLO. Không bắt buộc trong lần này.

### 6.3 Launch
- `launch/inspection_manual.launch.py`: simulator (cảnh `pipeline_inspection.scn`) + keyboard teleop.
- `launch/inspection_auto.launch.py`: simulator + follower + detector (+ rqt_image_view cho debug image, tùy chọn).
- Script tương ứng: `run_inspection.sh manual|auto`.

**Tiêu chí xong:** ở chế độ AUTO, robot tự lặn, tìm thấy ống, đi hết ≥ 80% chiều dài ống mà không đâm vào ống hoặc đáy, xuất được báo cáo khuyết tật và bảng đánh giá so với ground truth.

---

## 7. Tài liệu và bàn giao

1. Cập nhật `simulation/README.md` (hoặc tạo `README_INSPECTION.md`) **bằng tiếng Việt**: cài đặt, build, chạy, bảng phím, chế độ AUTO, cấu trúc file mới, cách sinh lại asset với seed khác.
2. `CHANGELOG_NANG_CAP.md`: theo từng giai đoạn, ghi **đã kiểm chứng gì, bằng cách nào**, và **giới hạn còn lại**.
3. `docs/screenshots/`: tối thiểu gồm toàn cảnh ống dài, cá, đèn tắt, đèn bật, cận cảnh vết nứt, cận cảnh gỉ, ảnh debug của detector, ảnh terminal chạy keyboard teleop.
4. Commit git theo từng giai đoạn, message rõ ràng (ví dụ `feat(scene): long pipeline with defects and fish`). **Không** commit `build/`, `install/`, `log/` (đã có trong `.gitignore`).

---

## 8. Thứ tự làm và cách báo cáo

1. Giai đoạn 0 (cài đặt, chạy lại bản gốc) → báo cáo.
2. Giai đoạn 1 (cảnh mới) → ảnh chụp → báo cáo.
3. Giai đoạn 2 (W/A/S/D) → báo cáo.
4. Giai đoạn 3 (tự động + phát hiện) → bảng đánh giá → báo cáo.
5. Tài liệu và bàn giao.

Sau mỗi giai đoạn, trả lời ngắn gọn: **đã làm gì, chạy lệnh gì để kiểm tra, kết quả thật (có ảnh), lỗi còn tồn tại, bước tiếp theo**. Nếu một yêu cầu không làm được với Stonefish (ví dụ không làm tối được bằng tham số sun), hãy nói rõ lý do, đưa ra phương án thay thế, rồi tiếp tục. Không được bỏ qua mà im lặng.
