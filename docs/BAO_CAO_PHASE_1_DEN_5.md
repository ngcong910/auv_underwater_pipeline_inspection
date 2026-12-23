# Báo cáo Phase 1 đến Phase 5

Ngày 23/12/2026. Mỗi mục ghi rõ phần **đã chạy kiểm chứng** và phần **giả định hoặc chưa làm**.

## Tóm tắt

| Phase | Kết quả | Kiểm chứng ở đâu |
|---|---|---|
| 1. Cấu trúc 3 phần | Xong. Mã cũ nằm nguyên trong `archive/` | Build trên Ubuntu 26.04 + ROS 2 Lyrical (CI) |
| 2. Robot, cảm biến, vùng thả | Xong | Nghiệm thu qua ROS 2 trên Ubuntu (CI), đo động lực học trên Windows |
| 3. Khung bốn gói ROS 2 | Xong. Thuật toán để sinh viên viết | Unit test và chạy thật bằng ROS 2 (CI) |
| 4. Đường ống, khuyết tật, môi trường | Xong | Unit test và ảnh render |
| 5. Dataset ảnh cặp | Xong công cụ và bộ thử 400 mẫu | `validate_dataset.py` đạt, có soi ảnh bằng mắt |
| 5. Đo trên GTX 1650 | **Chưa làm** | Cần chạy trên laptop đó |

## Nghiệm thu qua ROS 2 (Ubuntu 26.04.1, Python 3.14, ROS 2 Lyrical, không đồ hoạ)

`ros2_ws/acceptance/acceptance_headless.py` chạy file launch thật rồi kiểm tra từ bên ngoài, chỉ qua topic:

| Kiểm tra | Kết quả |
|---|---|
| Tắt máy, thả nghiêng | Từ -12,0° / 6,0° về 0,0° / -1,2° sau 14 s, tự nổi 1,2 m, rotor đứng yên |
| Tần số | IMU 100, áp suất 20, DVL 10, độ cao 10, trạng thái thruster 100, ground truth 50 Hz |
| Xung từng thruster, hai chiều | 16/16 đúng hướng theo ma trận phân bổ lực |
| Sáu trục, hai chiều, qua `control_node` | 12/12 đúng trục và đúng dấu |
| Watchdog | Ngừng gửi lệnh: rotor từ 2.100 về dưới 0,1 |
| Dừng khẩn cấp | Rotor về 0, chỉ chạy lại sau khi reset và chọn lại chế độ |
| `control_node` bị tắt đột ngột | Rotor về 0 |
| Dòng chảy 0,20 / -0,15 m/s | Robot trôi đúng 0,20 / -0,15 m/s |
| Tắt mô phỏng bằng Ctrl+C | Kết thúc sạch, không sập |

Camera (dựng hình bằng CPU) gửi ảnh 1200 × 800 `rgb8`, nội tham số đúng, topic ground truth tách khỏi cảm biến.

Bài nghiệm thu trên ROS 2 thật tìm ra hai lỗi mà kiểm tra trên Windows không thấy, đã sửa: `thruster_test` chờ các node khác quá ngắn, và
bản mô phỏng không đồ hoạ bị sập lúc tắt vì không dừng luồng vật lý.

## Mười điểm thiếu trong yêu cầu

| # | Đã làm | Còn lại |
|---|---|---|
| 1. Robot | Một file `vehicle.yaml` sinh ra mesh, va chạm, `.scn` và ma trận 6 × 8. Watchdog 0,5 s. Tốc độ tới lớn nhất 0,75 m/s (trước: 0,37) | **Mọi thông số là giả định**, chưa cân đo robot thật. Stonefish chỉ nhận một khối lượng nước kèm cho mọi trục |
| 2. Vùng thả | Bốn cấu hình; mặc định cách ống 8 m, sâu 1,5 m, nghiêng 10° / -8°, lệch hướng 60° | |
| 3. Cảm biến | Đúng tần số yêu cầu, một topic lệnh duy nhất, sonar bật tắt bằng cấu hình | |
| 4. Đường ống | Ống đơn 30 m và 1.000 m, khuỷu cong không hở, vùi khoảng 25 % | |
| 5. Khuyết tật | Vết nứt từ 0,3 mm, ăn mòn; mỗi khuyết tật có texture và mesh nhãn riêng | Chưa so với ảnh ống thật |
| 6. Môi trường | Nước, ánh sáng, dòng chảy là các file riêng; không còn cá | Đèn trong cảnh chạy trực tiếp mạnh gấp 12 lần thật do giới hạn phơi sáng của Stonefish |
| 7. Ảnh cặp | PNG không nén mất mát, lệch trung vị 0,03 pixel | |
| 8. Nhãn | LabelMe JSON, 3 mặt nạ, metadata, chia tập không rò rỉ. Gói `labelme` 5.5.0 và 7.11.1 mở được cả 400 file (2.491 đa giác); đa giác khớp mặt nạ, IoU thấp nhất 0,99 | |
| 9. Khung ROS 2 | Bốn gói, ba file launch, `safety.py`, teleop | PID, EKF, FSM, bám ống, thị giác, AI: **sinh viên viết** |
| 10. Hiệu năng | Tách cấu hình xem trước và chụp dataset | **Chưa đo trên GTX 1650** |

## Tốc độ trên máy phát triển

RTX 4070 SUPER, Windows, cửa sổ 960 × 540, chất lượng `low`, mỗi cấu hình 8 s. **Không suy ra được cho GTX 1650.**

| Cảnh | Cấu hình | FPS | Hệ số thời gian thực | VRAM thêm |
|---|---|---:|---:|---:|
| 30 m | xem trước | 589 | 1,00 | 321 MiB |
| 30 m | chụp dataset | 608 | 1,00 | 468 MiB |
| 1.000 m | xem trước | 250 | 1,00 | 740 MiB |
| 1.000 m | chụp dataset | 254 | 1,00 | 1.195 MiB |

## Giới hạn lớn nhất của bộ thử 400 mẫu

Bộ này dùng để kiểm chứng công cụ, **chưa phải tập huấn luyện tốt cho vết nứt**:

- 212 nhãn vết nứt có bề rộng trung vị trên ảnh chỉ **0,15 pixel** (0,44 mm nhìn từ 1,3 m); 43 vết rộng từ 1/3 pixel, 3 vết rộng từ 1 pixel.
- Trong ảnh suy giảm, 109/212 vết nứt và 145/250 vùng ăn mòn thuộc mức `not_visible`. Ngay trong ảnh tham chiếu nước trong, chỉ 130/212 vết nứt và 178/250 vùng ăn mòn nhìn rõ (ΔE ≥ 5, CNR ≥ 1, ≥ 20 pixel).
- Nguyên nhân là hình học: camera 1200 pixel góc rộng 90° chỉ cho 0,6 pixel/mm ở 1 m. Nâng cấp ảnh không tạo lại được thông tin mà camera không ghi.

**Đã thử hướng khắc phục:** bộ `closeup_v1` (300 mẫu) chụp cách ống 0,5–1,0 m với ống kính hẹp 50°. Vết nứt rộng trung vị 0,72 pixel và 93/104 vết nhìn thấy được trong ảnh suy giảm, so với 56/212 ở bộ đầu. Ống kính 50° là giả định; nhóm cần chốt camera thật trước khi thu bộ lớn. So sánh chi tiết: `simulation/dataset/README.md`.

## Lựa chọn đã tự quyết, cần nhóm xác nhận

1. **Thruster** theo vỏ trắng: 4 ngang chéo 45° và 4 đứng, thay cho 8 thruster nghiêng của MOLA.
2. **Hai cần đèn hai bên là đề xuất**, robot thật chưa có. Đèn sát camera làm nước sáng lên và che mất ống. Cấu hình `nose` giữ đúng vị trí vẽ trên vỏ.
3. **Shader đèn được sửa trong một bản sao** khi chụp dataset, vì shader gốc của Stonefish không làm đèn yếu đi theo khoảng cách. Thư viện gốc giữ nguyên; `--stock-shaders` để dùng bản gốc.
4. **Giấy phép** bốn gói mới là GPL-3.0-or-later, giống `stonefish_ros2`.

## Việc cần làm trên laptop GTX 1650

```bash
bash ros2_ws/build.sh
python3 simulation/scripts/generate_pipeline.py --preset development
cmake -S simulation/scripts/sim_tool -B simulation/scripts/sim_tool/build -DCMAKE_BUILD_TYPE=Release
cmake --build simulation/scripts/sim_tool/build -j4
source ros2_ws/install/setup.bash
python3 simulation/scripts/sim_tool/selftest.py --tool simulation/scripts/sim_tool/build/auv_sim_tool
python3 simulation/scripts/benchmark_simulator.py --part both --out benchmark_gtx1650.json
```

Lệnh cuối ghi FPS, hệ số thời gian thực, VRAM và tần số từng topic ra `benchmark_gtx1650.json`.
