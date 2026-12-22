# Báo cáo Phase 0: kiểm toán repo (chỉ đọc)

Ngày 22/12/2026, nhánh `main`, commit `dd47be1`. Không sửa mã nguồn và không chạy mô phỏng.

Nhãn dùng trong báo cáo:

- **[Mã]**: thấy trực tiếp trong mã nguồn hoặc file cấu hình.
- **[Tính]**: tính bằng CPU từ số liệu trong repo.
- **[Log]**: đo từ file log có sẵn.
- **[Repo ghi]**: README hoặc changelog ghi, chưa chạy lại.
- **[Cần chạy]**: phải mở mô phỏng mới kết luận được.

`main.cpp` và các file `.h` là file trong `simulation/mola_standalone/`. File `.scn` nằm trong `simulation/mbari_vehicles_sim/stonefish_ws/src/MOLA_AUV/mola_auv_sim/scenarios/`.

## Kết luận chính

Mô phỏng, công cụ sinh ống và công cụ thu dữ liệu dùng lại được. Không cần viết lại từ đầu. Tuy vậy có năm vấn đề phải xử lý trước khi viết bộ điều khiển mới:

1. **Nhiễu góc của IMU lớn bất thường.** File `.scn` đặt nhiễu 0,1 / 0,1 / 0,5, và Stonefish hiểu là radian, tức khoảng 5,7° / 5,7° / 28,6°. Log EKF có sẵn cho thấy hướng ước lượng lệch tới 34–39° khi robot gần như đứng yên.
2. **Tự hành hiện tại phụ thuộc tọa độ ống có sẵn**, kể cả khi màn hình ghi `TRACK_CAM`.
3. **Sonar đang bị tắt trong mã**, nên trạng thái `TRACK_FLS` không bao giờ xảy ra.
4. **Phía ROS 2 chưa có tự hành.** Bấm `M` sang AUTO thì node ngừng gửi lệnh, còn thruster giữ nguyên lệnh cuối.
5. **Texture ống 500 m quá thô cho vết nứt mảnh.** Mỗi pixel texture rộng 3–5 mm, nên không thể hiện được vết nứt 1 mm.

## 1. Kiến trúc hiện tại

| Phần | Vị trí | Ghi chú |
|---|---|---|
| Thư viện Stonefish 1.6 | `simulation/Library`, `3rdparty` | Giữ nguyên |
| Ứng dụng C++ độc lập | `simulation/mola_standalone` (khoảng 6.700 dòng) | Gộp điều khiển, tự hành, thị giác, thu dữ liệu và giao diện. Riêng `main.cpp` dài 2.636 dòng |
| Bản Windows | `../windows_native/mola_pipeline_win` | 9 file nguồn giống hệt bản trên, chỉ khác `CMakeLists.txt`. Phải sửa hai nơi |
| ROS 2 | `simulation/mbari_vehicles_sim/stonefish_ws/src` | `stonefish_ros2`, `mola_auv_sim`, `mola_auv_control` |
| Công cụ Python | `tools/` | Sinh cảnh, thu dữ liệu, tạo nhãn, chấm điểm |
| AI | `ai/` | Detector v1, v2, v3 và mô hình phân đoạn ống |

Bản C++ độc lập và bản ROS 2 là **hai chương trình riêng** cùng đọc file `.scn`. Vì vậy vòng điều khiển C++ không chạy cùng lúc với node ROS 2 khi dùng `run_mola.sh`. Nguy cơ tranh lệnh nằm ở các node ROS 2 với nhau: `keyboard_teleop`, `mola_auv_joy_teleop` và `drive_mola.py` cùng gửi vào một topic.

## 2. Chức năng thực tế và giới hạn

| Chức năng | Trạng thái |
|---|---|
| Lái tay, giữ độ sâu, cân bằng (C++) | Có [Mã] |
| Tự hành ống 82 m: 80/82 m, 0 va chạm, F1 75% | [Repo ghi]. Đo ngày 03/12, **trước** khi mã đổi sang EKF và tắt sonar ngày 04/12. Chưa có bằng chứng bản hiện tại đạt lại kết quả này |
| Bám ống bằng sonar | Không hoạt động: `main.cpp:667` tắt FLS và không gắn hàm nhận dữ liệu [Mã] |
| Tự hành không cần bản đồ | Chưa có. Không có waypoint thì robot chỉ bám được khi camera đã thấy ống; mất dấu là `LOST`, xoay tại chỗ |
| AI phát hiện khuyết tật v3 | mAP50 0,324 trên 2.326 ảnh mô phỏng; riêng vết nứt 0,355 [Log] |
| Điều khiển tự hành qua ROS 2 | Chưa có [Mã] |
| Biên dịch ROS 2 tự động (CI) | Chưa có; CI chỉ build bản độc lập trên Ubuntu 24.04 [Mã] |

## 3. Vật lý và thuật toán điều khiển

**Thruster [Mã, Tính].** Vị trí và góc của 8 thruster trong `mola_auv_500m_white.scn` khớp hoàn toàn với bảng trong `main.cpp:283` và `thruster_allocation.py`. Ma trận 6×8 có hạng 6, nên robot điều khiển được cả 6 bậc tự do. Chiều các trục đúng. Đây là cấu hình **8 thruster nghiêng 45°** của MOLA.

Hai điểm cần sửa:

- **Lực không tuyến tính theo lệnh.** Stonefish tính lực theo bình phương tốc độ quay, còn mã phân bổ coi là tuyến tính. Chiều quay ngược cũng mạnh hơn (15,8 N so với 11,5 N mỗi thruster). Kết quả là lệnh đi ngang hết cỡ sinh thêm khoảng 8,6 N đẩy tới, lệnh lặn sinh thêm khoảng 8 N. Lệnh nhỏ thì lực còn yếu hơn nhiều so với mong muốn.
- **Node joystick dùng quy ước dấu trục Z ngược** với hai nơi kia (`mola_auv_joy_teleop.py:140`). Cần điều khiển đang tự bù dấu nên vẫn lái được, nhưng không được trộn ma trận này với bộ điều khiển mới.

**Bộ điều khiển [Mã].**

| Vòng | C++ (100 Hz) | ROS 2 bàn phím (20 Hz) |
|---|---|---|
| Roll/Pitch | PD, đo từ EKF | Chỉ có P, đo từ odometry chuẩn của simulator |
| Độ sâu | PD, đo từ **vị trí thật** | PD, đo từ odometry chuẩn |
| Hướng (lái tay) | Không giữ hướng | Không giữ hướng |
| Vận tốc (lái tay) | Không có, phím W chỉ là % ga | Không có |
| Khâu tích phân | Không có | Không có |

## 4. Giao tiếp ROS 2

| Topic | Kiểu | Ghi chú |
|---|---|---|
| `/mola_auv/controller/thruster_setpoints_sim` | `Float64MultiArray` (8) | Lệnh vào duy nhất |
| `/mola_auv/camera/image_color` | `Image` | Tên thật có đuôi `/image_color` |
| `/mola_auv/segmentation/image_raw`, `/mola_auv/depth/image_depth` | `Image` | Dùng cho dữ liệu |
| `/mola_auv/navigator/imu`, `/pressure`, `/dvl` | `Imu`, `FluidPressure`, `DVL` | Cảm biến |
| `/mola_auv/navigator/altitude` | `sensor_msgs/Range` | **Node bàn phím đăng ký sai kiểu `Float64`**, nên không nhận được độ cao |
| `/mola_auv/navigator/odometry` | `Odometry` | **Dữ liệu chuẩn (ground truth)**, chỉ nên dùng để chấm điểm |
| `/mola_auv/mode` | `String` | Có gửi, không có node nào nhận |

Các lỗi khác [Mã]:

- **Giữ lệnh cuối khi mất điều khiển.** Trong AUTO, `keyboard_teleop.py:181` thoát mà không gửi lệnh dừng. File `.scn` không khai báo `watchdog`, nên thruster tiếp tục chạy. Node bị treo cũng gây hậu quả tương tự.
- **Không kiểm tra dữ liệu cũ** của odometry.
- `run_mola.sh` chỉ mở robot MOLA gốc và chưa có cảnh 500 m, trong khi README ghi mọi cảnh mặc định dùng robot trắng.
- `package.xml` của `mola_auv_control` thiếu khai báo `nav_msgs`, `sensor_msgs`, `std_srvs`, `cv_bridge`.
- `mola_auv_joy_teleop.py:34` ghi cứng đường dẫn `/home/ale/...`.

## 5. Cảm biến

Đọc từ `mola_auv_500m_white.scn`, dòng 374–460.

| Cảm biến | Tần số | Nhận xét |
|---|---:|---|
| IMU | 10 Hz | Chậm cho cân bằng, nhiễu góc quá lớn (mục 6) |
| Áp suất | 1 Hz | Chậm. Nhiễu 0,1 Pa, tương đương khoảng 0,01 mm nước, lý tưởng quá mức |
| DVL kèm độ cao | 5 Hz | Dùng được, nên tăng lên |
| Odometry | 10 Hz | Dữ liệu chuẩn |
| Camera RGB, phân vùng, độ sâu | 10 Hz | 1200×800, góc nhìn 90°, cùng vị trí |
| Sonar FLS | 10 Hz | Bản C++ tắt; bản ROS 2 không bị dòng tắt này ảnh hưởng |

EKF nằm ở `ekf_navigation.h`. Nó khởi tạo từ vị trí thật và khi chạy mạng ống còn dùng waypoint để sửa sai lệch ngang.

## 6. Nguy cơ mất ổn định

| Mức | Vấn đề | Căn cứ |
|---|---|---|
| Cao | Nhiễu góc IMU tính bằng radian. Hai log EKF (mỗi log 17 mẫu, khoảng 8 giây) có sai số hướng với độ lệch chuẩn 18–19°, lớn nhất 34° và 39,5° | [Mã, Log] |
| Cao | Thruster giữ lệnh cuối khi không có lệnh mới | [Mã] |
| Cao | Trọng tâm và tâm nổi gần như trùng nhau theo mesh vật lý. Robot không có mô-men tự cân bằng, mất điều khiển là có thể nghiêng tự do | [Tính], [Cần chạy] để xác nhận |
| Trung bình | Lực phân bổ tuyến tính trong khi thruster theo bình phương | [Mã, Tính] |
| Trung bình | Khối lượng tính từ mesh là 28,4 kg, mã ghi 29,6 kg. Có thể do cách Stonefish cộng khối lượng | [Tính], [Cần chạy] |
| Trung bình | Vỏ trắng cao 0,21 m nhưng khối va chạm cao 0,44 m. Robot có thể "chạm" vật khi hình vẫn còn cách khoảng 10–14 cm | [Tính] |
| Thấp | Robot luôn xuất phát ngay trên ống, thẳng hướng, nên chưa thử được khả năng phục hồi | [Mã] |

**Vỏ trắng và vật lý không khớp.** Vỏ vẽ 4 thruster đứng và 4 thruster ngang, còn vật lý là 8 thruster nghiêng 45°. Nhóm cần chọn một trong hai (mục 12).

## 7. Thành phần dùng lại được

**Sinh đường ống: `tools/gen_pipeline_500m.py`**

- Đường kính đã đúng 0,5 m. Trục 100 đoạn liền nhau, không hở.
- Khúc cua gập tối đa 36°, để lại khe hình nêm khoảng 16 cm ở mép ngoài. Hiện mặt bích dài 18 cm che vừa khít. Bản 1 km nên dùng khuỷu cong thật.
- Ống chỉ nằm trên cát, gần như không bị vùi, trừ 3 đoạn. Yêu cầu là vùi khoảng 25% chu vi.
- Có 480 khuyết tật, trong đó 140 vết nứt, vùng nứt dài 0,21–1,05 m.
- Texture 1024×512 cho đoạn 5 m, tức 4,9 mm/pixel dọc ống và 3,1 mm/pixel quanh ống. Muốn có vết nứt 1–2 mm cần mesh khe nứt riêng hoặc texture nét hơn nhiều.
- Camera nhìn vết nứt 1 mm rộng khoảng 1,2 pixel ở 0,5 m và 0,6 pixel ở 1 m.

**Thu dữ liệu**

| Công cụ | Dùng lại | Cần đổi |
|---|---|---|
| `StepPairedCollector` (`main.cpp:1334`) | Ghim robot, đổi độ đục khi đang chạy, chụp nhiều mức tại cùng góc. **Đây là nền tảng tốt cho cặp degraded/reference** | Cá theo quỹ đạo và hạt lơ lửng vẫn chuyển động giữa các lần chụp; mask chỉ lưu ở mức đầu |
| `collect_pipeline_500m.py` | Lấy mẫu góc chụp, chia tập theo đoạn ống | Đang đổi sang JPEG, xóa ảnh gốc, depth, mask, metadata. Bỏ nhãn theo ngưỡng khoảng cách và độ đục (dòng 288–295, 381) |
| `build_pipeline_v2_labels.py` | Chiếu 3D sang 2D, kiểm tra che khuất | Nhãn vết nứt là vùng bao, không phải đúng hình vết nứt |
| `label_review.py` | Xuất và nhập LabelMe | Đổi nhãn `pipe` thành `pipeline`, `crack:minor` thành `crack` |
| `generate_dataset_scenes.py` | Khe nứt bằng mesh riêng, nên có mask từng pixel | Chỉ có 2 mẫu nứt cho mỗi miền |

**Hai lưu ý quan trọng về dữ liệu**

- **Ảnh đang bị xử lý thêm bằng CPU.** `ApplyOpticalPostProcess` cộng thêm suy hao, tán xạ, mờ và hạt lên ảnh Stonefish, kể cả ảnh nước trong. Metadata không ghi điều này. Ảnh reference phải tắt bước này, ảnh degraded phải ghi rõ. Ảnh qua ROS 2 không có bước này nên hai nguồn ảnh sẽ khác nhau.
- **Khuyết tật ống 500 m được in vào texture.** Camera phân vùng chỉ thấy "ống", không tách được vết nứt. Cần thêm mask riêng cho khuyết tật.

**Điểm đính chính so với tài liệu Google Docs:** mục B viết rằng khó đổi độ đục khi đang chạy. Mã hiện tại đã làm được việc này bằng `Ocean::SetWaterType`, nên không bắt buộc phải chạy lại hai lần theo log tọa độ.

## 8. Kiến trúc ba phần đề xuất

```text
simulation/   Stonefish, cảnh, robot, thu dữ liệu. Chỉ mô phỏng và xuất cảm biến
ros2_ws/src/  stonefish_ros2, auv_control, auv_navigation, auv_perception, auv_bringup
ai/           Tạm lưu trữ mô hình cũ, chưa huấn luyện
```

Nguyên tắc:

- `auv_control` là nơi **duy nhất** gửi lệnh thruster. Các node khác chỉ gửi vận tốc mong muốn.
- Odometry chuẩn đổi sang tên có chữ `ground_truth`, chỉ node chấm điểm được đọc.
- `AUTO_SURVEY` theo waypoint tách hẳn khỏi tự hành bằng thị giác.
- Bản C++ độc lập giữ lại để thu dữ liệu và đối chứng.

## 9. Kế hoạch theo từng file

| File hoặc thư mục | Hành động |
|---|---|
| `simulation/Library`, `3rdparty`, `stonefish_ros2` | Giữ, không di chuyển |
| `simulation/mola_standalone/*` | Giữ. Thêm cờ tắt xử lý ảnh CPU, bật lại FLS theo tùy chọn |
| `../windows_native/mola_pipeline_win/*.cpp, *.h` | Bỏ bản sao, trỏ CMake về `simulation/mola_standalone` |
| `mola_auv_500m_white.scn` | Tạo bản mới cho nghiên cứu: sửa nhiễu IMU, tần số, thêm `watchdog`. Giữ bản cũ |
| `thruster_allocation.py` | Chuyển sang `auv_control`, thêm nghịch đảo đường cong lực đẩy và kiểm thử |
| `keyboard_teleop.py` | Viết lại thành node gửi vận tốc, chuyển sang `auv_control` |
| `mola_auv_joy_teleop.py`, `drive_mola.py` | Lưu trữ |
| `ros2_seg_collector.py` | Sửa đồng bộ thời gian trước khi dùng lại |
| `vision_autonomy.h` | Giữ làm chuẩn đối chứng, viết lại phần bám ống trong `auv_perception` |
| `multi_pipe_autonomy.h`, cảnh `network_*`, `reef*`, `coral_reef*` | Lưu trữ |
| `gen_pipeline_500m.py` | Giữ, viết bản mới có tham số chiều dài: 30 m để phát triển, 1.000 m để đánh giá |
| `collect_pipeline_500m.py` | Giữ bản YOLO, viết bản mới lưu PNG, mask, metadata |
| `ai/` | Chuyển mô hình cũ vào kho lưu trữ, không xóa |
| `run_mola.sh` | Thêm cảnh 30 m, 500 m và lựa chọn robot trắng |

Tại thời điểm kiểm tra, repo có thay đổi chưa commit ở `tools/gen_defects.py` và một số file trong `reports/`. File `reports/inspection_report.json` hiện là một lần chạy ngắn 8 giây; kết quả 82 m vẫn còn trong git. Nên commit hoặc cất các thay đổi này trước Phase 1.

## 10. Rủi ro và phụ thuộc

| Rủi ro | Cách giảm |
|---|---|
| Di chuyển thư mục làm hỏng CMake và script | Tạo `ros2_ws` mới, chuyển từng package, build lại sau mỗi bước |
| Chưa có nơi kiểm thử ROS 2 trên máy này. Theo `NATIVE_SETUP.txt`, máy đã chạy được ROS 2 là Ubuntu 26.04, ROS 2 Lyrical, GTX 1650 | Chốt máy chạy ROS 2 trước Phase 3, thêm bước build ROS 2 vào CI |
| GTX 1650 chỉ có 4 GB VRAM, ba camera 1200×800 cùng chạy | Tắt camera phân vùng và độ sâu khi không thu dữ liệu |
| Bỏ bản đồ ống thì tự hành có thể kém đi rõ rệt | Chấp nhận và báo cáo trung thực, bắt đầu với cảnh 30 m |
| Vết nứt nhỏ hơn 1 pixel | Chốt cỡ nứt, khoảng cách và độ phân giải trước khi thu dữ liệu |

## 11. Kế hoạch kiểm chứng

| Bước | Nội dung | Đạt khi |
|---|---|---|
| V1 | Đo khối lượng, trọng tâm, tâm nổi, độ nổi trong simulator | Có số liệu và khớp giá trị dùng trong mã |
| V2 | Xung lực từng thruster và từng trục | Đúng chiều, lực lệch trục dưới 5% |
| V3 | Đứng yên 60 giây, đo nhiễu cảm biến | Sai số hướng hợp với nhiễu đã khai báo |
| V4 | Thả nghiêng 15° và lệch hướng, có dòng chảy ngang | Về cân bằng, không dao động tăng dần |
| V5 | Ngắt node điều khiển giữa chừng | Thruster về 0 trong thời gian watchdog |
| V6 | Lái tay ở các mức 0,10–1,00 m/s | Đo được vận tốc thật, ghi rõ mức không đạt |
| V7 | Tìm và bám ống 30 m, không có bản đồ, nhiều lần với seed khác nhau | Báo cáo cả lần hỏng |
| V8 | Chụp cặp ảnh cùng một điều kiện hai lần | Hai ảnh trùng nhau; sau đó mới đổi độ đục |
| V9 | Bộ thử 300–500 mẫu, mở bằng LabelMe | Nhãn khớp mask, không trùng đoạn ống giữa các tập |

Các ngưỡng trên là đề xuất, nhóm có thể điều chỉnh.

## 12. Cần nhóm quyết định trước Phase 1

1. **Kiểu thruster:** giữ vật lý 8 thruster nghiêng 45° rồi sửa vỏ cho khớp, hay đổi vật lý theo robot thật 4 đứng và 4 ngang? README ghi vỏ trắng dựng theo robot thật của nhóm, nên **đề xuất đổi vật lý theo robot thật**; khi đó cần kích thước, khối lượng và vị trí thruster đo từ robot. Giữ cấu hình cũ thì nhanh hơn nhưng kết quả không đại diện cho robot thật.
2. **Máy chạy ROS 2:** dùng máy Ubuntu 26.04 với GTX 1650, hay dựng Ubuntu trên máy RTX 4070 SUPER?
3. **Cho phép lưu trữ** các cảnh mạng ống, rạn san hô và mô hình AI cũ theo mục 9.
