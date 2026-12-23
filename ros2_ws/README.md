# ROS 2 workspace

Năm gói cho **Ubuntu 26.04 + ROS 2 Lyrical**, viết bằng Python (`rclpy`), riêng cầu nối là C++:

| Gói | Nhiệm vụ |
|---|---|
| `stonefish_ros2` | Cầu nối giữa Stonefish và ROS 2, chạy mô phỏng |
| `auv_control` | Phân bổ lực 8 thruster, an toàn, lái bàn phím, kiểm tra thruster; khung PID và ba bộ điều khiển |
| `auv_navigation` | Đọc cảm biến, trạng thái nhiệm vụ; khung ước lượng trạng thái, tìm ống, bám ống, đi theo waypoint |
| `auv_perception` | Đọc ảnh, nạp mô hình, ghi tư thế để thu dataset; khung thị giác cổ điển và nhận dạng khuyết tật |
| `auv_bringup` | File launch, cấu hình, dòng chảy, kiểm tra kết nối |

**Repo cố ý không viết sẵn** PID, giữ độ sâu, cân bằng, EKF, máy trạng thái, bám ống hay AI. Các phần đó là bài làm của sinh viên, xem [Phần sinh viên tự viết](#phần-sinh-viên-tự-viết).

## 1. Cài đặt và build

Cài ROS 2 Lyrical theo hướng dẫn chính thức, rồi cài các gói cần thiết (một lần):

```bash
sudo apt install build-essential cmake libglm-dev libsdl2-dev libfreetype-dev libgl-dev libpcl-dev \
  python3-colcon-common-extensions python3-numpy python3-yaml python3-pil python3-opencv \
  ros-lyrical-pcl-conversions ros-lyrical-image-transport ros-lyrical-vision-msgs \
  ros-lyrical-visualization-msgs ros-lyrical-tf2-ros ros-lyrical-diagnostic-msgs
```

Build. Lần đầu có build cả thư viện Stonefish nên mất vài phút:

```bash
bash ros2_ws/build.sh
```

Sinh đường ống 30 m (một lần, không nằm trong git):

```bash
python3 simulation/scripts/generate_pipeline.py --preset development
```

Nếu máy còn thư mục `simulation/install` của bố cục cũ, script sẽ báo. Thư mục đó không dùng nữa, xóa được sau khi build xong.

## 2. Chạy

Mỗi terminal mới đều phải nạp workspace trước:

```bash
source ros2_ws/install/setup.bash
```

### Lái tay

```bash
ros2 launch auv_bringup manual.launch.py          # terminal 1
ros2 run auv_control keyboard_teleop              # terminal 2, bấm phím trong cửa sổ này
```

| Phím | Tác dụng |
|---|---|
| `W` / `S` | Tiến / lùi |
| `A` / `D` | Quay trái / quay phải |
| `Q` / `E` | Dạt trái / dạt phải |
| `R` / `F` | Lên / xuống |
| `+` / `-` | Đổi mức tốc độ: 0,10; 0,30; 0,50; 0,75; 1,00 m/s |
| `Space` | Dừng chuyển động ngang (tiến, dạt, quay) |
| `L` | Bật/tắt đèn |
| `N` | Ghi một mẫu dataset |
| `C` | Bật/tắt ghi liên tục |
| `M` | Chuyển MANUAL ↔ AUTO |
| `V` | Đổi góc quan sát. Phím này chỉ gửi tên góc nhìn lên `/auv/ui/observer_view`; hiện chưa có node nào nhận, cửa sổ Stonefish vẫn xoay bằng chuột |
| `Esc` | **Dừng khẩn cấp** |

Terminal không báo được lúc nhả phím, nên mỗi lần bấm có tác dụng 0,6 giây. Muốn đi liên tục thì giữ phím. Mức tốc độ và thời gian giữ phím nằm ở mục `keyboard_teleop` trong `controllers.yaml`; sửa xong thì chạy kèm file đó:

```bash
ros2 run auv_control keyboard_teleop --ros-args \
  --params-file ros2_ws/src/auv_control/config/controllers.yaml
```

> **Tắt bộ gõ tiếng Việt** trong terminal lái. Bộ gõ đổi `w` thành `ư`, `dd` thành `đ` nên robot sẽ không nhận phím.

Khi chưa có bộ điều khiển, lệnh vận tốc chỉ được nhân với một hệ số thành lực (vòng hở). Robot nổi lên chậm, trôi theo dòng và lệch hướng là **đúng**; ổn định robot là việc của bộ điều khiển bạn viết. Tốc độ đạt được trong mô phỏng, nước lặng:

| Lệnh | Tiến | Dạt | Xuống | Quay |
|---|---|---|---|---|
| 0,30 | 0,30 m/s | 0,31 m/s | 0,31 m/s | 0,30 rad/s |
| 0,50 | 0,42 m/s | 0,40 m/s | 0,41 m/s | 0,48 rad/s |
| 1,00 | 0,60 m/s | | | 0,82 rad/s |

Tiến hết công suất đạt khoảng 0,72 m/s, nên mức 1,00 m/s vượt khả năng của robot. Đây là số mô phỏng với thông số giả định, **chưa đo trên robot thật**.

### Các chế độ khác

```bash
ros2 launch auv_bringup simulator.launch.py       # chỉ mô phỏng: robot trôi như tàu tắt máy
ros2 launch auv_bringup autonomous.launch.py      # thêm navigation_node và perception_node
ros2 launch auv_bringup survey.launch.py samples:=12 dataset_dir:=/data/thu   # ảnh cặp, không lái robot
```

Ở `autonomous.launch.py` robot chỉ bắt đầu khi bạn bấm `M` trong terminal lái. Khi chưa viết phần tự hành, trạng thái sẽ ghi `no automatic command received` và thruster đứng yên.

`survey.launch.py` cần công cụ C++ `auv_sim_tool`, xem cách build trong `simulation/README.md`.

Tham số hay dùng, ghép vào cuối lệnh launch:

| Tham số | Ý nghĩa |
|---|---|
| `scenario:=pipeline_1000m` | Cảnh 1 km (phải sinh trước bằng `--preset pipeline_1000m`) |
| `water:=turbid`, `lighting:=low_ambient` | Loại nước, ánh sáng |
| `current:=cross_flow` | Dòng chảy: `calm`, `steady_along`, `cross_flow`, `time_varying` |
| `deployment:=offset_mid_water` | Vị trí và góc thả robot |
| `sensors:=full` | Thêm sonar, ảnh phân đoạn, ảnh độ sâu (nặng) |
| `overrides:='sensors.fls={enabled: true, rate_hz: 5}'` | Chỉ bật thêm sonar. Cách viết này đổi được mọi giá trị trong các file cấu hình môi trường |
| `headless:=true` | Không cửa sổ, không camera, không cần card đồ họa; hợp để thử điều khiển |
| `quality:=low` | `low`, `medium` hoặc `high`. Mặc định `low` cho card 4 GB |
| `prime:=true` | Ép dùng card NVIDIA trên laptop hai GPU (mặc định tự nhận) |

Xem hết tham số bằng `--show-args`, xem các cấu hình môi trường bằng `python3 simulation/scripts/compose_scenario.py --list`.

## 3. Kiểm tra kết nối và thruster

```bash
ros2 run auv_bringup topic_check                  # mọi cảm biến có gửi đúng tần số không
ros2 run auv_control thruster_test axes           # đẩy thử 6 trục qua control_node
ros2 run auv_control thruster_test pulse          # chạy thử từng thruster, phải tắt control_node
```

Cả hai lệnh `thruster_test` in bảng chiều chuyển động mong đợi so với chiều thấy được và lưu file JSON. `axes` cần `manual.launch.py` đang chạy và phải đóng terminal lái; `pulse` chỉ cần `simulator.launch.py`.

Chạy unit test (không cần mô phỏng), trong thư mục của từng gói:

```bash
cd ros2_ws/src/auv_control && python3 -m unittest discover -s test
```

## 4. Topic

Khung thế giới NED (x bắc, y đông, z xuống), khung thân FRD (x trước, y phải, z xuống), đơn vị SI, góc radian.

**Mô phỏng gửi ra**

| Topic | Kiểu | Tần số |
|---|---|---|
| `/auv/sensors/imu` | `sensor_msgs/Imu` | 100 Hz |
| `/auv/sensors/pressure` | `sensor_msgs/FluidPressure` (áp suất tương đối, độ sâu = p / ρg) | 20 Hz |
| `/auv/sensors/dvl` | `stonefish_ros2/DVL` (`altitude` < 0: mất đáy, vận tốc không dùng được) | 10 Hz |
| `/auv/sensors/altitude` | `sensor_msgs/Range` | 10 Hz |
| `/auv/sensors/camera/image_raw`, `camera_info` | `sensor_msgs/Image`, `CameraInfo` | 10 Hz |
| `/auv/sensors/fls/image`, `display` | `sensor_msgs/Image` | khi bật sonar |
| `/auv/thrusters/state` | `stonefish_ros2/ThrusterState` | 100 Hz |
| `/auv/ground_truth/odometry` | `nav_msgs/Odometry` | 50 Hz |

`/auv/ground_truth/*` là vị trí thật của mô phỏng, **chỉ dùng để chấm điểm và ghi dataset**. Không được đưa vào điều khiển, dẫn đường hay nhận dạng; unit test sẽ báo lỗi nếu vi phạm.

**Mô phỏng nhận vào**

| Topic, service | Kiểu | Ghi chú |
|---|---|---|
| `/auv/thrusters/setpoints` | `std_msgs/Float64MultiArray` | 8 số trong [-1, 1], thứ tự T1..T8. Chỉ `control_node` được gửi |
| `/auv/environment/current_velocity` | `geometry_msgs/Vector3` | Dòng chảy, m/s, NED |
| `/auv/lights/left`, `/auv/lights/right` | service `std_srvs/SetBool` | Đèn |

**Giữa các gói**

| Topic, service | Kiểu | Từ → đến |
|---|---|---|
| `/auv/control/mode` | `std_msgs/String`: `IDLE`, `MANUAL`, `AUTO`, `TEST` | người lái → control, navigation |
| `/auv/control/manual_command` | `geometry_msgs/TwistStamped` (m/s, rad/s, khung thân) | người lái → control |
| `/auv/control/auto_command` | `geometry_msgs/TwistStamped` | navigation → control |
| `/auv/control/test_wrench` | `geometry_msgs/WrenchStamped` (N, N·m) | `thruster_test` → control |
| `/auv/control/wrench` | `geometry_msgs/WrenchStamped` | control → ghi log |
| `/auv/safety/estop` | `std_msgs/Bool` | người lái → control |
| `/auv/safety/reset` | service `std_srvs/Trigger` | người lái → control |
| `/auv/safety/status` | `diagnostic_msgs/DiagnosticArray` | control, 2 Hz |
| `/auv/navigation/odometry` | `nav_msgs/Odometry` | navigation, khi đã viết bộ ước lượng |
| `/auv/navigation/mission_state` | `std_msgs/String` | navigation |
| `/auv/navigation/status` | `diagnostic_msgs/DiagnosticArray` | navigation, 2 Hz, nêu tên phần chưa viết |
| `/auv/perception/pipeline_mask`, `pipeline_centerline`, `pipeline_pose`, `defects`, `status` | xem `perception_node.py` | perception |
| `/auv/perception/image_enhanced` | `sensor_msgs/Image` | perception, chỉ khi đã nạp mô hình cải thiện ảnh |
| `/auv/dataset/capture_once`, `/auv/dataset/recording` | `std_msgs/Empty`, `Bool` | người lái → dataset_recorder |

## 5. An toàn

`control_node` đưa cả 8 thruster về 0 ngay lập tức khi gặp một trong các trường hợp sau, và ghi lý do vào `/auv/safety/status`:

- có dừng khẩn cấp;
- lệnh cũ hơn 0,5 giây, hoặc chế độ không được gửi lại trong 2 giây (ví dụ terminal lái bị đóng);
- có số NaN hoặc vô cực trong lệnh hay trong kết quả của bộ điều khiển;
- bộ điều khiển của bạn gây lỗi (ngoại lệ): tự động dừng khẩn cấp, node không bị tắt.

Mô phỏng còn một lớp nữa: thruster tự dừng nếu 0,5 giây không có lệnh mới, kể cả khi `control_node` bị tắt đột ngột.

Mở lại sau khi dừng khẩn cấp:

```bash
ros2 service call /auv/safety/reset std_srvs/srv/Trigger
```

Sau khi mở, `AUTO` và `TEST` bị từ chối cho đến khi bạn chọn `IDLE` hoặc `MANUAL` một lần, để robot không tự chạy tiếp ngoài ý muốn.

## Phần sinh viên tự viết

Mỗi file đã có sẵn lớp, tham số, đầu vào, đầu ra, đơn vị và danh sách những điều một lời giải đúng phải xử lý. Chỗ cần viết được đánh dấu `TODO(student)`. Chưa viết thì node vẫn chạy và báo `not implemented` trong log và topic trạng thái.

Các file dưới đây nằm trong `ros2_ws/src/<tên gói>/`, ví dụ `ros2_ws/src/auv_control/auv_control/pid.py`.

| File | Việc cần làm | Bật ở đâu |
|---|---|---|
| `auv_control/pid.py` | Bộ PID một trục | |
| `auv_control/attitude_controller.py` | Giữ thăng bằng, giữ và quay hướng | `config/controllers.yaml`, `attitude_controller.enabled` |
| `auv_control/depth_controller.py` | Giữ độ sâu hoặc độ cao | `depth_controller.enabled` |
| `auv_control/velocity_controller.py` | Giữ vận tốc | `velocity_controller.enabled` |
| `auv_navigation/state_estimation.py` | Ước lượng trạng thái từ cảm biến | `config/navigation.yaml` |
| `auv_navigation/mission_fsm.py` | Quyết định chuyển trạng thái nhiệm vụ | `config/navigation.yaml` |
| `auv_navigation/pipeline_search.py`, `pipeline_following.py`, `waypoint_navigation.py` | Tìm ống, bám ống, đi theo waypoint | `config/navigation.yaml` |
| `auv_perception/classical_vision.py`, `pipeline_geometry.py` | Tìm ống bằng thị giác cổ điển, tính vị trí ống so với robot | `config/perception.yaml` |
| `auv_perception/inference.py`, `defect_processing.py` | Chạy mô hình đã huấn luyện, xử lý khuyết tật | `config/perception.yaml`, `weights/README.md` |

Mỗi gói có sẵn mẫu test bị bỏ qua (`test/test_student_*.py`). Viết xong module nào thì xóa dòng `@unittest.skip` của module đó.

### Gợi ý thứ tự làm

1. **Quan sát trước khi điều khiển.** Lái tay vòng hở, ghi lại robot trôi, nghiêng, nổi thế nào khi không có bộ điều khiển. Đây là mốc để so sánh.
2. **`pid.py`** và các test của nó, chưa cần mở mô phỏng.
3. **Từng bộ điều khiển một**, bắt đầu với một trục, cảnh `headless:=true`, nước lặng. Đạt rồi mới bật trục khác và thêm dòng chảy.
4. **Ước lượng trạng thái.** So với `/auv/ground_truth/odometry` để tính sai số, rồi đổi `feedback_source: navigation` trong `controllers.yaml`.
5. **Máy trạng thái và waypoint** trên cảnh 30 m.
6. **Thị giác cổ điển, hình học ống, bám ống.** Thử thêm nước đục, ánh sáng yếu, mất dấu ống.
7. **Mô hình học sâu** sau cùng, khi phần trên đã chạy ổn định.

Ở mỗi bước, đổi một thứ một lần, chạy lặp lại nhiều lượt và ghi cả lần thất bại.

### Sửa mã và thử lại

Sau khi sửa file Python hoặc YAML phải build lại gói đó (vài giây):

```bash
bash ros2_ws/build.sh --packages-select auv_control
```

Khi chỉnh hệ số nhiều lần, không cần tắt mô phỏng. Chạy `simulator.launch.py` ở một terminal, còn `control_node` chạy riêng với file YAML trong thư mục nguồn, sửa xong chỉ cần `Ctrl+C` rồi chạy lại:

```bash
ros2 run auv_control control_node --ros-args \
  --params-file ros2_ws/src/auv_control/config/controllers.yaml
```

## 6. File cấu hình

| File | Nội dung |
|---|---|
| `auv_control/config/controllers.yaml` | Hệ số vòng hở, giới hạn, thời gian chờ, tham số các bộ điều khiển, bàn phím |
| `auv_control/config/thrusters.yaml` | Vị trí, hướng, lực và ma trận phân bổ 6×8. **Không sửa tay**: file do `simulation/scripts/generate_vehicle.py` sinh ra từ `vehicle.yaml` |
| `auv_navigation/config/navigation.yaml` | Tham số dẫn đường |
| `auv_perception/config/perception.yaml` | Tham số ảnh, mô hình, ghi dataset |
| `auv_bringup/config/simulation.yaml` | Giá trị mặc định của các tham số launch |
| `auv_bringup/config/sensors.yaml` | Bộ cảm biến, tần số mong đợi |
| `auv_bringup/config/mission.yaml` | Thông số từng nhiệm vụ, cài đặt thu ảnh cặp |

## 7. Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| Launch báo `the generated files of this scenario are missing` | Chạy đúng lệnh in trong thông báo để sinh đường ống |
| Robot không nhận phím | Tắt bộ gõ tiếng Việt, bấm phím trong đúng terminal lái, xem dòng trạng thái ở cuối terminal |
| Trạng thái `operating mode is older than 2 s` | Terminal lái đã đóng. Mở lại `keyboard_teleop` |
| Trạng thái `AUTO refused after an emergency stop` | Bấm `M` để về `MANUAL`, rồi bấm `M` lần nữa |
| Mô phỏng chậm trên laptop hai GPU | Thử `prime:=true`, giữ `quality:=low`, `sensors:=development_preview` |
| Nhiều máy cùng mạng chạy ROS 2 và nhiễu nhau | Đặt `export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` trong mọi terminal |
| Đổi YAML nhưng không thấy tác dụng | Build lại gói chứa file đó |
| Không có file `simulation/scripts` | Workspace phải nằm trong repo; nếu không, đặt `export AUV_PROJECT_ROOT=<thư mục repo>` |

Giấy phép: bốn gói `auv_*` theo GPL-3.0-or-later, vì dùng message của `stonefish_ros2` (GPL-3.0).
