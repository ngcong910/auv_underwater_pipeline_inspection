# Cấu hình môi trường

Mỗi nhóm là một thư mục, mỗi cấu hình là một file YAML nhỏ. `compose_scenario.py` ghép chúng với đường ống và robot thành một file `.scn`. Đổi nhóm này không ảnh hưởng nhóm kia.

```bash
python3 simulation/scripts/compose_scenario.py --list     # xem tất cả cấu hình
python3 simulation/scripts/compose_scenario.py --scenario development --water turbid --lighting low_ambient
python3 simulation/scripts/compose_scenario.py --scenario development --set water.jerlov=0.40 --set deployment.right_m=2.0
```

| Thư mục | Ý nghĩa | Các cấu hình |
|---|---|---|
| `water/` | Độ đục, hạt lơ lửng, khối lượng riêng | `clear`, `coastal_mild`, `coastal`, `turbid`, `very_turbid`, `extreme` |
| `lighting/` | Mặt trời, công suất và góc của từng đèn, độ phơi sáng | `daylight`, `low_ambient`, `very_low_ambient`, `uneven_lamps`, `harsh_lamp` |
| `currents/` | Dòng chảy, tối đa 0.4 m/s | `calm`, `steady_along`, `cross_flow`, `time_varying` |
| `deployment/` | Vị trí và tư thế thả robot, tính theo đầu ống | `offset_near_surface`, `offset_mid_water`, `strong_disturbance`, `over_pipe_aligned` |
| `sensors/` | Bật tắt và tần số cảm biến | `development_preview`, `dataset_capture`, `full`, `physics_only` |
| `common.yaml` | Phần dùng chung: bộ giải vật lý, vật liệu, ma sát | |

## Những điều dễ nhầm

- **Nước.** Số `jerlov` của Stonefish không tăng đều theo độ đục: từ 0.46 đến 0.65 nước lại **trong hơn**. Vì vậy các cấu hình được xếp theo hệ số suy giảm ánh sáng xanh lục (ghi sẵn trong từng file) và công cụ từ chối mọi giá trị trong khoảng đó.
- **Dòng chảy.** Trong Stonefish dòng chảy chưa có tác dụng cho tới khi gọi dịch vụ ROS `enable_currents` (nút môi trường của `auv_bringup` làm việc này). Khi đang chạy có thể đổi vận tốc qua topic `/auv/environment/current_velocity` (m/s, hệ NED). Cấu hình `time_varying` lấy pha từ `seed` nên lần chạy nào cũng giống nhau.
- **Vùng thả.** `over_pipe_aligned` đặt robot ngay trên ống, chỉ để kiểm tra công cụ. Không dùng nó để đánh giá bộ điều khiển.
- **Cảm biến.** `physics_only` không có camera, sonar và đèn. Bản mô phỏng không đồ họa bắt buộc dùng cấu hình này, vì nó dừng ngay khi cảnh có camera hoặc đèn.
- **Phơi sáng** (`exposure_*` trong `lighting/`) chỉ dùng cho công cụ chụp ảnh cặp. Bản mô phỏng ROS luôn tự động phơi sáng, nên cảnh `low_ambient` khi chạy trực tiếp trông sáng hơn ảnh trong dataset.

Các số ở đây là giả định hợp lý để thử thuật toán, không phải kết quả đo tại hiện trường.
