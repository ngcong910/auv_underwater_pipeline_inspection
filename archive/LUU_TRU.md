# Kho lưu trữ

Thư mục này giữ **nguyên vẹn** mã, cảnh, mô hình AI, dữ liệu mẫu, báo cáo và công cụ của giai đoạn trước. Không có file nào bị xóa; lịch sử git của từng file vẫn còn (`git log --follow <file>`).

Bố cục bên trong giống hệt thư mục gốc cũ của repo (`simulation/`, `tools/`, `config/`, `ai/`, `docs/`, `reports/`...), nên các đường dẫn tương đối trong mã cũ vẫn đúng.

| Phần cũ | Ở đây |
|---|---|
| Mô phỏng độc lập C++ (tự lái, EKF, bám ống) | `simulation/mola_standalone/` |
| Robot MOLA, RICKETTS, các cảnh mạng ống, rạn san hô, ống 82 m và 500 m | `simulation/mbari_vehicles_sim/` |
| Mã huấn luyện và mô hình `.onnx` | `ai/` |
| Công cụ sinh cảnh, thu ảnh YOLO | `tools/` |
| Báo cáo Phase 0 và báo cáo đo mô phỏng | `docs/` |

Hai phần **không** nằm ở đây vì vẫn đang dùng:

- Thư viện Stonefish 1.6: `simulation/stonefish/`
- Cầu nối ROS 2: `ros2_ws/src/stonefish_ros2/`

## Chạy lại bản cũ

```bash
bash archive/simulation/build_standalone_linux.sh
bash archive/simulation/run_standalone_linux.sh inspection minimal --auto
```

CI `legacy_simulator.yml` tự build và chạy thử bản này mỗi khi `archive/` hoặc thư viện Stonefish thay đổi.

> **Không chạy bộ điều khiển C++ cũ cùng lúc với ROS 2.** Mã trong thư mục này có bộ tự lái riêng; nền tảng mới chỉ nhận lệnh thruster từ ROS 2.
