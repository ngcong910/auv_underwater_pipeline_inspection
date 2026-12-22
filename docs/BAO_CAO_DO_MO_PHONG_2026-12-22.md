# Báo cáo đo hiện trạng mô phỏng (22/12/2026)

Đo trên bản Windows, RTX 4070 SUPER. **Mục 1–5 là hiện trạng trước khi sửa**, mã tại commit `dd47be1`. Mục 6 và 7 là những gì đã sửa và kết quả đo lại. Mỗi cấu hình 82 m chạy **một lần** (riêng cấu hình mặc định `minimal` chạy hai lần), nên chênh lệch nhỏ giữa các lượt chưa có ý nghĩa thống kê.

Số liệu thô và script: [reports/baseline_2026-12-22/](../reports/baseline_2026-12-22/).

## 1. Kết luận chính

1. **Robot trắng gần như không phát hiện được khuyết tật (0–1/16) vì đèn nằm sát camera.** Trả đèn về vị trí của robot gốc thì phát hiện lại được 10/16.
2. **Robot chậm hơn tốc độ mà autopilot yêu cầu.** Đẩy tiến hết công suất chỉ đạt 0,37 m/s, autopilot đặt 0,42 m/s.
3. **Nhiễu góc IMU quá lớn** làm robot lắc và mất khoảng 15–20% tốc độ.
4. **Vị trí EKF trôi 13–17 m cuối tuyến 82 m**, chủ yếu do `yaw_drift`.
5. **Robot không tự cân bằng khi tắt thruster.**
6. **Kết quả F1 75% trong README không tái lập được với mã hiện tại.** Mức cao nhất đo được là 56% (robot gốc).

## 2. Nhiệm vụ 82 m

Chấm theo tiêu chí của README: đúng lớp, sai số vị trí 3D không quá 0,50 m, 16 khuyết tật.

| Cấu hình | Tiến độ | Thời gian | TP | FP | F1 |
|---|---:|---:|---:|---:|---:|
| README (03/12, robot gốc) | 80/82 m | 265 s | 15 | 9 | 75% |
| Robot trắng, mặc định, `minimal` | 80/82 m | 421 s | 1 | 4 | 10% |
| Robot trắng, mặc định, `high` | 80/82 m | 433 s | 0 | 4 | 0% |
| Robot trắng, IMU nhiễu theo độ, `minimal` | 80/82 m | 356 s | 1 | 6 | 9% |
| Robot trắng, `--nav gt`, độ đục 0,34, `high` | 80/82 m | 378 s | 0 | 3 | 0% |
| **Robot trắng, đèn ở vị trí cũ**, `--nav gt`, 0,34, `high` | 80/82 m | 340 s | 10 | 12 | 53% |
| **Robot gốc**, `--nav gt`, 0,34, `high` | 80/82 m | 334 s | 10 | 10 | 56% |

Hai lượt khác (`run82_ekf`, `run82_gt`) dừng ở giới hạn 330 giây, tại 61 m và 74 m, nên không đưa vào bảng.

"Mặc định" là điều khiển bằng góc nghiêng EKF và độ đục thay đổi theo vùng.

## 3. Lỗi vị trí đèn

![Trên: robot trắng hiện tại. Dưới: robot trắng với đèn ở vị trí cũ](screenshots/white_robot_light_placement.png)

*Trên: đèn hiện tại. Dưới: đèn ở vị trí robot gốc. Cùng thời điểm mô phỏng (17 s và 50 s). Hai hàng khác nhau thêm một điểm: hàng trên đã tắt lớp hiệu ứng ảnh CPU.*

Đèn robot trắng cách trục giữa 7 cm, còn ở robot gốc khoảng 45 cm. Đèn sát ống kính chiếu sáng lớp nước ngay trước camera, tạo màn sương tán xạ ngược. Độ sáng trung bình của ảnh tăng từ khoảng 45 lên 93, còn vật thể gần như mất tương phản.

Các nguyên nhân khác đã thử và loại trừ:

| Giả thuyết | Kết quả trên D01–D05 |
|---|---|
| Lớp hiệu ứng ảnh CPU | Tắt đi: robot trắng vẫn 0/5, robot gốc 4/5 cả khi bật lẫn tắt |
| Bán kính đèn 0,015 so với 0,14 | Chỉ đổi bán kính: 1/5 |
| Vị trí và thông số đèn robot gốc | Trả về như cũ: 4/5, bằng robot gốc |

**Ảnh hưởng tới dataset:** cả 9 file robot `_white.scn` đều đặt đèn cách trục 7–10 cm, trong đó có cảnh 500 m mà `tools/collect_pipeline_500m.py` dùng để thu ảnh. Máy này không có ảnh dataset 500 m nên chưa kiểm tra được. Nếu máy khác đã thu ảnh bằng cảnh này trước khi sửa, cần xem lại hoặc thu lại.

Tán xạ ngược khi đèn gần camera cũng xảy ra ngoài thực tế. Nếu robot thật đặt đèn sát camera như vậy, đây là vấn đề thiết kế cần xử lý chứ không chỉ là lỗi mô phỏng.

## 4. Vật lý robot (nước lặng, không ống)

| Đại lượng | Đo được |
|---|---|
| Khối lượng thân (chưa gồm 2 cụm đèn) | 28,27 kg; mã điều khiển dùng 29,64 kg |
| Khối lượng nước kèm (added mass) | 85,7 kg, **bằng nhau ở cả ba trục** |
| Nổi | Gần trung tính: nổi 1 cm sau 30 s |
| Tốc độ tối đa tiến / ngang / lặn | 0,37 / 0,27 / 0,31 m/s |
| Tốc độ quay tối đa | 59°/s |
| Lực đẩy tiến tối đa | 61 N |
| Hệ số cản tiến, theo hộp bao 0,51 × 0,44 m | khoảng 3,9 |

- **Không có mô-men hồi phục.** Thả ở góc nghiêng 30°, sau 30 s robot nghiêng 43°. Trọng tâm và tâm nổi trùng nhau theo phương đứng.
- **Lệch trục khi không ổn định.** Sau 10 s đẩy hết công suất: lặn làm robot nghiêng dọc 28°, đi ngang làm robot quay 19°. Mã coi lực tỉ lệ thuận với lệnh, trong khi lực thật theo bình phương và chiều lùi mạnh hơn chiều tiến, nên sinh lực tiến ký sinh khoảng 8 N. Riêng phần quay khi đi ngang là do lực cản của thân robot: sau khi bù lực thruster nó vẫn còn (mục 6).
- **Bộ ổn định hoạt động đúng** khi có góc nghiêng chính xác: đưa 30° về dưới 3° sau 4 s.
- **Hệ số cản cao bất thường.** Vật dạng hộp thường khoảng 1–2. Cần đối chiếu với robot thật trước khi tin các con số tốc độ.

## 5. IMU và EKF

| | Nhiễu hiện tại | Nhiễu hiểu theo độ |
|---|---:|---:|
| Tốc độ trung bình trên 82 m | 0,19 m/s | 0,22 m/s |
| Lắc roll (độ lệch chuẩn) | 1,4–1,6° | 0,24° |
| Sai số vị trí EKF cuối tuyến | 15,3 m | 13,2 m |

- `angle="0.1 0.1 0.5"` được Stonefish đọc theo **radian** (5,7° / 5,7° / 28,6°). Nhiều khả năng người viết cảnh định ghi theo độ, nhưng đây là suy đoán.
- `yaw_drift="0.001"` là 0,001 rad/s, tức **3,4° mỗi phút**, sau 356 s lệch 20°. EKF ở cảnh này không có cảm biến nào hiệu chỉnh hướng, nên sửa nhiễu góc không hết được độ trôi.
- Autopilot cảnh 82 m chưa bị lạc vì vẫn dùng vị trí thật của mô phỏng. Nếu chuyển sang dùng EKF như yêu cầu của đề tài, sai số 13–15 m sẽ làm robot rời khỏi ống.

## 6. Đã sửa gì và kết quả

| Sửa đổi | File |
|---|---|
| Đèn trở về vị trí và thông số của robot gốc | 9 file `mola_auv*_white.scn` |
| Nhiễu góc, nhiễu tốc độ góc và `yaw_drift` của IMU hiểu theo độ | 9 file `mola_auv*_white.scn` |
| Khối phao chính dời lên 2,5 cm, tâm nổi cao hơn trọng tâm khoảng 2 cm | 9 file `mola_auv*_white.scn` |
| Bù quan hệ lực theo bình phương và lệch tiến/lùi | `main.cpp`, `thruster_allocation.py` |
| Tốc độ mục tiêu mặc định 0,42 → 0,30 m/s | `main.cpp`, `README_INSPECTION.md` |

Robot gốc và robot có tay được sửa đơn vị IMU sau đó (mục 7), nhưng vẫn chưa có sửa đổi về cân bằng. Hai sửa đổi trong `main.cpp` áp dụng cho mọi robot. Bản Windows đã build lại từ mã mới.

**Nhiệm vụ 82 m, robot trắng, điều khiển bằng EKF, cấu hình mặc định:**

| | Trước (`high`) | Sau (`high`) | Trước (`minimal`) | Sau (`minimal`) |
|---|---:|---:|---:|---:|
| Tiến độ | 80/82 m | 80/82 m | 80/82 m | 80/82 m |
| Thời gian | 433 s | 330 s | 421 s | 323 s |
| Phát hiện đúng / báo sai | 0 / 4 | 8 / 7 | 1 / 4 | 10 / 7 |
| F1 | 0% | 52% | 10% | 61% |
| Lắc roll (độ lệch chuẩn) | 1,41° | 0,08° | 1,43° | 0,08° |
| Sai số vị trí EKF cuối tuyến | 16,8 m | 0,24 m | 15,3 m | 0,24 m |

Thêm một lượt `high` với độ đục cố định 0,34: 9 đúng, 9 sai, F1 53%.

**Vật lý:**
- Thả ở 30°, không dùng thruster: về 0,3° sau 4 s (trước: tăng lên 43°).
- Lặn hết công suất: nghiêng dọc tối đa khoảng 7,5° (trước 28°).
- Đi ngang hết công suất: hết trôi tiến ký sinh (0,033 → 0,004 m/s), nhưng vẫn quay 1,8°/s.
- Bộ phân bổ Python: 20.000 lệnh ngẫu nhiên đều cho đúng hướng lực và mô-men (chỉ tính các lệnh ngoài vùng tuyến tính hóa gần 0).

**Kiểm tra cảnh:** mọi cảnh dùng 9 file đã sửa đều mở được. Cảnh mạng ống chạy thử 150 s, EKF lệch dưới 0,1 m.

### Các con số là giả định, cần thay bằng số của robot thật

- **IMU:** 0,1°, 0,5°, 0,05°/s và trôi 3,6°/giờ. Đây là cách hiểu theo độ của số cũ, chưa phải datasheet. Sai số EKF 0,24 m phụ thuộc trực tiếp vào các số này.
- **Tâm nổi cao hơn trọng tâm 2 cm.**
- **Vị trí đèn** cách trục khoảng 45 cm, nằm ngoài vỏ robot trắng (nửa bề rộng khoảng 25 cm). Robot thật cần tay đỡ đèn, hoặc phải thử lại với vị trí đèn khả thi.
- **Lực cản và khối lượng nước kèm** chưa đổi, vẫn cao bất thường.

## 7. Autopilot lái bằng EKF

Trước đây autopilot ống 82 m dùng vị trí thật của mô phỏng. Giờ các phần sau lấy dữ liệu từ EKF, DVL và camera:

- bám ống, giữ độ sâu, điều khiển tốc độ và hướng;
- đo tiến độ và quyết định dừng ở cuối ống;
- ghi tọa độ khuyết tật (tư thế camera ước lượng thay vì tư thế thật);
- giữ độ sâu ở chế độ lái tay.

Vị trí thật chỉ còn dùng để: khởi tạo EKF lúc bắt đầu, mô phỏng nước và cá, hiển thị, ghi log và chấm điểm. Autopilot vẫn cần **bản đồ tuyến ống** (`pipeline_waypoints.csv`) để biết độ sâu ống và điểm cuối. Cờ `--nav gt` vẫn dùng vị trí thật như cũ để so sánh.

| Ống 82 m, lái bằng EKF | Tiến độ | Thời gian | Lệch thật so với ống (TB / tối đa) | EKF lệch cuối tuyến | Đúng / sai | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Robot trắng, `high` | 80/82 m | 322 s | 0,07 / 0,73 m | 0,21 m | 7 / 7 | 47% |
| Robot trắng, `minimal` | 80/82 m | 318 s | 0,07 / 0,72 m | 0,24 m | 10 / 8 | 59% |
| Robot gốc, `minimal` | 80/82 m | 318 s | 0,07 / 0,73 m | 0,24 m | 10 / 9 | 57% |
| Robot có tay, `minimal` | 80/82 m | 319 s | 0,06 / 0,70 m | 0,21 m | 10 / 5 | 65% |

Độ bám ống ngang với lúc lái bằng vị trí thật (trung bình 0,07 m). F1 của robot trắng thấp hơn mục 6 một chút (47% so với 52%, 59% so với 61%); sai số vị trí khuyết tật trung bình khoảng 0,11–0,13 m.

**Sửa kèm:** đơn vị nhiễu IMU của 14 file robot còn lại. Với IMU cũ, robot gốc lái bằng EKF lạc khỏi ống 6 m và chỉ đi được 42 m.

VRAM cao nhất khi chạy tối đa ba mô phỏng cùng lúc: 6,2 GB, tính cả các ứng dụng khác trên máy.

## 8. Đính chính và sửa thêm

- **Đính chính:** bản trước của báo cáo ghi cảnh mạng ống "báo dư tiến độ" (37,5 m thành 184,9 m). Nhận định đó **sai**; cách tính % phủ của mạng ống không có lỗi. Nguyên nhân thật: chương trình tìm thư mục `config/` thiếu một cấp, nên khi chạy từ ngoài thư mục dự án nó không nạp bản đồ mạng ống, file vùng nước đục và mô hình AI mà không báo lỗi. Đã sửa. Với bản đồ đúng, robot đi 21 m thì báo phủ 24 m.
- **Hệ quả:** các lượt ở mục 2, 6 và 7 dùng vùng nước đục mặc định trong mã, không phải `config/turbidity_zones.json`.
- **Đã sửa thứ tự góc** cho `--replay-log` và `--replay-images`. Chưa chạy lại phép so sánh bộ dò cổ điển với AI.
- **Cảnh mạng ống:** bỏ bước hiệu chỉnh hướng bằng camera trong EKF, vì nó làm góc hướng ước lượng dao động tới 20°.
- **Cờ mới `--no-optical-fx`:** tắt lớp sương và hạt vẽ bằng CPU lên ảnh camera. Mặc định vẫn bật.

### F1 75% của README là có thật

Build lại đúng mã ngày 03/12 (`78f302f`) và chạy trên thư viện, cảnh hiện tại: **80/82 m, 15 đúng, 10 sai, F1 73%**. Vậy cảnh và thư viện không đổi kết quả; phần tụt là do thay đổi trong mã từ ngày 04/12.

Hai thay đổi trong đó làm giảm phát hiện: lớp sương và hạt vẽ bằng CPU chồng lên ảnh đã có độ đục của Stonefish, và độ đục thay đổi theo vùng.

| Robot trắng, `high`, lái bằng EKF | Đúng / sai | F1 | Thời gian |
|---|---:|---:|---:|
| Tắt hiệu ứng ảnh, độ đục 0,34 | 14 / 14 | 64% | 292 s |
| Bật hiệu ứng ảnh, độ đục 0,34 | 9 / 8 | 55% | 321 s |
| Tắt hiệu ứng ảnh, độ đục theo vùng | 6 / 16 | 32% | 308 s |
| **Cấu hình mặc định** (bật hiệu ứng, độ đục theo vùng), đồ họa `minimal` | 6 / 7 | 41% | 351 s |

Lượt mặc định đi hết 80/82 m, lệch ống trung bình 0,18 m, EKF lệch 0,35 m ở cuối tuyến. Bản `high` của lượt này không chạy xong được vì VRAM của máy vượt 10 GB, nên dòng cuối không so trực tiếp được với ba dòng trên.

Tắt hiệu ứng ảnh giúp tìm được nhiều khuyết tật hơn (14 so với 9) nhưng báo sai cũng nhiều hơn. So với 73% của mã cũ, phần chênh còn lại chủ yếu là báo sai (14 so với 10), chưa tìm nguyên nhân.

**Cần nhóm quyết định khi thu dataset:** ảnh đang bị làm đục hai lần. Nên chọn một nguồn độ đục và ghi rõ trong bài báo.

Cảnh mạng ống sau khi sửa EKF: độ lệch chuẩn góc hướng giảm từ 4,3° xuống 0,4°; sai số vị trí 5 cm khi kết thúc lượt 200 s, tối đa 0,52 m trong lượt.

## 9. Còn tồn tại

- Bộ dò cổ điển được chỉnh theo màu và độ sáng của một điều kiện nước, nên kém hẳn khi độ đục thay đổi. Lớp nứt yếu nhất.
- **EKF chính xác được như vậy là nhờ IMU giả định khá tốt.** Với IMU thật kém hơn, cần dùng thêm camera để hiệu chỉnh hướng và độ lệch ngang.
- `thruster_allocation.py` mới kiểm tra bằng tính toán, chưa chạy trong ROS 2.
- Bản Linux: CI trên Ubuntu 24.04 build, đóng gói và chạy thử không màn hình thành công. Chưa chạy lại nhiệm vụ 82 m trên Linux.
- Mỗi cấu hình sau khi sửa chạy một lần. GPU có game chạy nền khi đo.
- Khi mở nhiều mô phỏng cùng lúc, có lượt dừng ngay lúc nạp file do tranh nhau file mesh. Nên mở cách nhau hơn 10 giây.
