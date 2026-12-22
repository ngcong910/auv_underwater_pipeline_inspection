# AUV kiểm tra đường ống ngầm: nền tảng mô phỏng và ROS 2

Đề tài sinh viên HCM-UTE: *Research and Simulation of an Autonomous Underwater Vehicle for Pipeline Following and Surface Defect Detection Using Deep Learning.*

Repo gồm ba phần độc lập:

| Thư mục | Nhiệm vụ |
|---|---|
| `simulation/` | Mô phỏng vật lý, đường ống, khuyết tật, quang học dưới nước, cảm biến và công cụ tạo dataset (Stonefish 1.6, C++/Python) |
| `ros2_ws/` | Cầu nối Stonefish ↔ ROS 2 và khung bốn gói để sinh viên tự viết thuật toán (Python, `rclpy`) |
| `ai/` | Để trống cho nghiên cứu Deep Learning sau này |
| `archive/` | Toàn bộ mã, cảnh, mô hình và báo cáo của giai đoạn trước, giữ nguyên |

## Nguyên tắc phân vai

- **Mô phỏng chỉ làm vật lý.** Không có PID, EKF, tự bám ống hay AI bên trong. Chưa chạy node điều khiển thì robot trôi như tàu thật tắt máy.
- **Robot chỉ di chuyển bằng lệnh cho 8 thruster** qua một topic ROS 2 duy nhất.
- **Thuật toán do sinh viên viết** trong `ros2_ws/src/`. Repo chỉ dựng sẵn khung, topic, cấu hình, bộ phân bổ lực và phần an toàn.
- **Số liệu chưa đo trên robot thật đều được ghi là giả định** ngay tại nơi khai báo.

## Tiến độ

- [x] Phase 1: cấu trúc ba phần, lưu trữ mã cũ, `stonefish_ros2` build trên Ubuntu 26.04 + ROS 2 Lyrical
- [ ] Phase 2: vật lý robot, cảm biến, vùng thả
- [ ] Phase 3: khung bốn gói ROS 2
- [ ] Phase 4: đường ống đơn, khuyết tật, môi trường
- [ ] Phase 5: ảnh cặp, nhãn LabelMe, bộ dữ liệu thử

Giấy phép: thư viện Stonefish và cầu nối `stonefish_ros2` theo GPLv3 (`simulation/stonefish/COPYING.txt`, `ros2_ws/src/stonefish_ros2/COPYING.txt`). Nguồn tài nguyên của giai đoạn trước: `archive/docs/NGUON_TAI_NGUYEN.md`.
