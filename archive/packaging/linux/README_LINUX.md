# MOLA AUV / ROV — Bản đóng sẵn cho Ubuntu 24.04 (Giải nén là chạy)

Gói chạy sẵn mô phỏng **Stonefish 1.6 + MOLA/ROV** kiểm tra đường ống ngầm kèm AI ONNX v3 (`defect_detector_v3.onnx` + `pipe_seg.onnx`). **Không cần biên dịch, không cần cài ROS 2, không cần Blender.**

---

## 1. Yêu cầu máy & thư viện hệ thống

- **Hệ điều hành:** Ubuntu 24.04 LTS (`x86_64`).
- **Card đồ hoạ:** Hỗ trợ **OpenGL ≥ 4.3** (yêu cầu của Stonefish 1.6). Nếu dùng card NVIDIA, cần cài sẵn driver NVIDIA chính thức.
- **Thư viện hệ thống cần cài bằng `apt` (chỉ 1 lệnh):**
  ```bash
  sudo apt-get update && sudo apt-get install -y libsdl2-2.0-0 libfreetype6 libgomp1
  ```
  *(Tùy chọn: cài thêm `mesa-utils` nếu muốn `./run.sh --check` hiển thị chi tiết phiên bản OpenGL/GPU; cài `ffmpeg` nếu muốn quay video MP4 bằng `--record-video`.)*
- **Thư viện đã đóng sẵn trong `lib/`:** `libStonefish.so` (Stonefish 1.6) và `libonnxruntime.so` (ONNX Runtime 1.23.2 CPU). Không đóng kèm `libGL`, driver GPU, `libc`, `libstdc++`, X11/Wayland hay SDL2 để tương thích đúng với hệ thống hiển thị của máy người dùng.

---

## 2. Cách chạy nhanh

```bash
# 1) Kiểm tra môi trường (thư viện, shader, OpenGL)
./run.sh --check

# 2) Mở mạng đường ống 292,7 m (mặc định robot trắng 8 thruster không tay kẹp, chế độ MANUAL 6-DOF)
./run.sh network high

# 3) Tự hành + AI ONNX v3 + camera bay tự do quan sát
./run.sh network high --auto --free-cam --detector ai --pipe-tracker ai

# 4) Các cảnh khác
./run.sh pipe500 high             # Tuyến ống đơn dài 500 m (480 khuyết tật đủ 8 nhóm/24 dạng, 3 đoạn vùi, 3 free-span, 80 cá)
./run.sh reef2 high               # Rạn san hô mới dựng lại bằng Blender (dốc 33°, 8 khối đá, cổng vòm, 2.500 san hô, 127 cá, ống cong 164 m, tia nắng)
./run.sh reef2 minimal            # Rạn san hô mới cho máy ít VRAM (~0,39 GB VRAM)
./run.sh inspection high          # Tuyến ống đơn 82 m (16 khuyết tật)
./run.sh reef high                # Rạn san hô bản cũ (153 cá; thêm --physical-water để xem màu nước vật lý)
./run.sh gallery high             # Phòng trưng bày 1.200 khuyết tật (tự bật --free-cam)
```

### Laptop hai card đồ hoạ (Intel/AMD + NVIDIA)
Chạy qua card rời NVIDIA bằng biến `USE_PRIME=1`:
```bash
USE_PRIME=1 ./run.sh network high
```

### Chọn robot (Robot trắng mặc định / ROV có tay / MOLA gốc)
- **Mặc định (mọi cảnh `network`, `reef2`, `inspection`, `reef`, `gallery`, `trainval`, `test`, `test_hard`, `pipeline`, `ocean`):** dùng **robot trắng 8 thruster không tay kẹp** (vỏ hiển thị dựng bằng Blender theo bố cục 4 thruster đứng + 4 thruster ngang chéo 45°; vật lý, 8 actuator thruster, đèn, camera và sonar giữ nguyên như MOLA; camera không bị vỏ che nên dùng được cho cả cảnh thu dataset).
- **Chọn robot ROV có hai tay kẹp:** thêm hậu tố `_rov` hoặc đặt `ROBOT=rov`:
  ```bash
  ./run.sh network_rov high
  ROBOT=rov ./run.sh inspection high
  ```
- **Quay về robot MOLA gốc:** thêm hậu tố `_mola` hoặc đặt `ROBOT=mola`:
  ```bash
  ./run.sh network_mola high
  ROBOT=mola ./run.sh inspection high
  ```

---

## 3. Card ít VRAM / máy yếu (ví dụ GTX 1650 4 GB hoặc card 2 GB)

Mức `minimal` dùng cửa sổ `1024×576`, tắt bóng đổ/AO/SSR/AA, 60 cá, nén texture sRGB S3TC và giới hạn cạnh `1024 px` trong khi vẫn giữ nguyên camera `1200×800`, sonar FLS và AI (AI ONNX chạy trên CPU, không tốn VRAM).

```bash
./run.sh inspection minimal                       # ~0,40 GB VRAM
./run.sh network minimal                          # ~0,72 GB VRAM (khuyên dùng cho GTX 1650 4 GB hoặc card 2 GB)
./run.sh network minimal --tex-compress 2         # ~0,51 GB VRAM (nén thêm normal map)
./run.sh network low                              # Mức cân bằng cho GTX 1650 4 GB
```

Bảng VRAM tham khảo *(**đo thực tế trên Windows 11, RTX 4070 SUPER**, chưa đo lại trên máy Ubuntu thật có card)*:

| Cảnh | Mức | Cấu hình | VRAM đỉnh | FPS TB (20 s cuối) |
|---|---|---|---:|---:|
| `network` (292,7 m) | `high` | Mặc định | `2.041,8 MB` | `165,5` |
| `network` (292,7 m) | `minimal` | Mặc định (`compress=1, max=1024, lazy=1, dedup=1`) | `720,6 MB` | `232,2` |
| `network` (292,7 m) | `minimal` | `--tex-compress 2` | `509,8 MB` | `110,8` |
| `inspection` (82 m) | `minimal` | Mặc định | `403,9 MB` | `237,2` |
| `inspection` (82 m) | `minimal` | `--tex-compress 2` | `386,3 MB` | `240,0` |
| `reef2` (rạn san hô mới + ống cong 164 m) | `high` | Mặc định (`--vivid`) | `1.105,1 MB` | `145,7` |
| `reef2` (rạn san hô mới + ống cong 164 m) | `minimal` | Mặc định (`--vivid`) | `392,6 MB` | `240,0` |

---

## 4. Phím điều khiển

| Phím | Chức năng |
|---|---|
| `V` | Chuyển đổi **Camera bám robot ↔ Bay tự do** |
| `W/S`, `A/D`, `Q/E`, `R/F` | Lái robot 6-DOF (tiến/lùi, xoay, trượt ngang, lặn/nổi) |
| `W/A/S/D`, `Space`/`Shift` (Bay tự do) | Di chuyển camera tự do; giữ `Shift` bay nhanh x3,5 |
| Chuột | Kéo chuột trái/phải xoay góc nhìn · Cuộn chuột để zoom |
| `M` · `J` | Chuyển **MANUAL ↔ AUTO** · Chuyển **Classic CV ↔ AI ONNX v3 ↔ Both** |
| `1 / 2 / 3 / 4` · `5` | Đổi độ đục (**Trong / Đục vừa / Đục nặng / Bão bùn**) · Bật/tắt mặt trời |
| `L` · `B` · `I / K` | Bật/tắt đèn · Đổi mức sáng · Nghiêng góc đèn |
| `P` · `O` · `N` · `Esc` | Bật/tắt PiP `SegCam` (đã tắt khung Sonar đỏ FLS để gọn màn hình và tiết kiệm VRAM) · Ẩn/hiện PiP · Chụp ảnh · Thoát |

Báo cáo khảo sát tự động lưu vào `./reports/` ngay bên trong thư mục gói đã giải nén.

---

## 5. Giới hạn & những gì KHÔNG nằm trong gói

- **Không bao gồm:** ROS 2 (`stonefish_ros2`, `mola_auv_control`), công cụ huấn luyện AI (`ai/train_*.py`), checkpoint `.pt`, và bộ dữ liệu ảnh S1–S4 / `pipeline_v2`. Muốn huấn luyện AI hoặc chạy ROS 2, hãy clone repo gốc tại `https://github.com/ngcong910/auv_underwater_pipeline_inspection`.
- **Trạng thái kiểm chứng:** Gói được biên dịch và kiểm tra cấu trúc (`ldd`, `--help`, `--check`, đường dẫn có dấu cách) tự động trên GitHub Actions Ubuntu 24.04; phần hiển thị OpenGL trên máy Ubuntu thật có card đồ hoạ cần người dùng xác nhận trên máy đích.
- **Giấy phép:** Xem thư mục `LICENSES/` (Stonefish GPLv3, ONNX Runtime MIT, `mbari_vehicles_sim`).
