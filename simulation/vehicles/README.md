# Robot `auv_white`

`auv_white/vehicle.yaml` là **nguồn số liệu duy nhất** của robot. Mọi file khác trong thư mục này, cùng với `ros2_ws/src/auv_control/config/thrusters.yaml`, đều do công cụ sinh ra, không sửa tay:

```bash
python3 simulation/scripts/generate_vehicle.py             # sinh lại mesh, .scn, rig, thrusters.yaml
python3 simulation/scripts/generate_vehicle.py --summary   # chỉ in các số suy ra
python3 simulation/scripts/generate_vehicle.py --check     # báo lỗi nếu file sinh ra đã cũ
python3 simulation/scripts/compose_scenario.py --write-defaults   # cập nhật robot trong các cảnh đã commit
```

> **Chưa có số đo nào của robot thật.** Kích thước lấy từ vỏ 3D vẽ theo ảnh chụp; khối lượng, lực đẩy, lực cản, vị trí cảm biến là ước lượng kỹ thuật. Mỗi số trong `vehicle.yaml` có `source` và `reason`. Khi đo được robot thật, sửa số ở đó, đổi `source: measured` rồi chạy lại các lệnh trên.

## Các file

| File | Nội dung |
|---|---|
| `vehicle.yaml` | Số liệu gốc, có ghi nguồn từng số |
| `auv_white.scn` | Robot đầy đủ để `<include>` vào cảnh viết tay |
| `meshes/auv_visual.obj` | Hình hiển thị: vỏ đã vẽ, bỏ 8 cánh quạt, thêm hai cần đèn, vỏ DVL và sonar |
| `meshes/propeller_right.obj`, `propeller_left.obj` | Cánh quạt quay theo thruster |
| `meshes/hull_physics.obj`, `duct_physics.obj`, `lamp_physics.obj` | Hình đơn giản cho va chạm và lực cản |
| `rig/camera.csv`, `lamps_boom.csv`, `lamps_nose.csv` | Vị trí camera và đèn cho `auv_sim_tool capture` |

Hệ trục thân: x tới trước, y sang phải, z xuống dưới, gốc ở tâm vỏ. Đơn vị SI, góc trong `.scn` và `.csv` là radian.

## Tám thruster

| | Vị trí x, y, z [m] | Hướng đẩy khi lệnh dương | Cánh |
|---|---|---|---|
| T1 ngang trước trái | 0.194, -0.192, 0.004 | tới và sang phải 45° | phải |
| T2 ngang trước phải | 0.194, 0.192, 0.004 | tới và sang trái 45° | trái |
| T3 ngang sau trái | -0.194, -0.192, 0.004 | tới và sang trái 45° | trái |
| T4 ngang sau phải | -0.194, 0.192, 0.004 | tới và sang phải 45° | phải |
| T5 đứng trước trái | 0.058, -0.180, 0.004 | xuống | trái |
| T6 đứng trước phải | 0.058, 0.180, 0.004 | xuống | phải |
| T7 đứng sau trái | -0.058, -0.180, 0.004 | xuống | phải |
| T8 đứng sau phải | -0.058, 0.180, 0.004 | xuống | trái |

Lệnh dương của thruster đứng đẩy robot **xuống**, vì trục z của thân hướng xuống và robot hơi nổi. Lực tĩnh lớn nhất mỗi thruster: 11.5 N chiều thuận, 8.97 N chiều nghịch (giả định). Ma trận phân bổ lực 6×8 quanh trọng tâm nằm trong `thrusters.yaml`.

## Robot phản ứng thế nào trong mô phỏng

Đo bằng `auv_sim_tool dynamics` ở 100 Hz, nước đứng yên, không có bộ điều khiển. Đây là số của **mô hình**, không phải của robot thật.

| Đại lượng | Kết quả |
|---|---|
| Khối lượng (tính cả nước trong vỏ) / khối lượng nước kèm | 17.48 kg / 10.0 kg cho mọi trục |
| Lực nổi dư, không có lệnh | +1.5 N, robot tự nổi lên khoảng 0.10 m/s và nằm ngang |
| Thả nghiêng 30° quanh trục x / quanh trục y | còn dưới 2° sau 2.1 s / 5.6 s |
| Tốc độ lớn nhất tới / lùi / ngang (thruster đứng bù lực nổi dư) | 0.75 / 0.67 / 0.55 m/s |
| Tốc độ lớn nhất xuống / lên | 0.59 / 0.55 m/s |
| Tốc độ xoay lớn nhất | 129 °/s |
| Mất lệnh quá 0.5 s | thruster tự về 0 |

Robot nổi dư nên khi chỉ đẩy ngang nó sẽ trôi lên, và khi trôi xiên như vậy lực cản lớn hơn; giữ độ sâu là việc của bộ điều khiển phía ROS 2.

## Giới hạn của mô hình

- Stonefish chỉ nhận **một** khối lượng nước kèm cho mọi trục. Ước lượng bằng công thức là khoảng 4.5 kg (tới), 10 kg (ngang), 16 kg (đứng).
- Lực cản của Stonefish gồm một phần tăng theo v³ và một phần theo v. Hệ số được chọn để đúng giá trị và độ dốc của định luật v² tại 0.4 m/s (tới) và 0.3 m/s (ngang, đứng); ở nửa hoặc gấp đôi tốc độ đó lực cao hơn khoảng 25 %.
- Lực cản đặt trên cả vỏ, ống chụp thruster và đèn. Nếu dồn hết lên vỏ, robot thả nghiêng 30° sẽ lắc hơn 13 s, không giống một robot có tám ống chụp ở hai bên.
- **Hai cần đèn là đề xuất**, không có trên robot thật. Đèn đặt sát camera (`lamps_nose.csv`, đúng vị trí vẽ trên vỏ) làm nước trước ống kính sáng lên và che mất ống. Đo trên ảnh mô phỏng cách ống 1 m, chỉ có đèn: độ tương phản của một vết ăn mòn là 0.26 với cần đèn và 0.08 với đèn mũi trong nước `coastal`; 0.18 và 0.02 trong nước `turbid`; bằng nhau trong nước `clear`.
- Camera của Stonefish không tự tăng độ nhạy quá một mức cố định, nên với đèn 3000 lm như thật, ảnh khi chạy trực tiếp gần như đen. Vì vậy đèn trong các cảnh `.scn` mạnh gấp 12 lần (`live_flux_factor`). File `rig/lamps_*.csv` và công cụ chụp ảnh cặp vẫn dùng 3000 lm, vì công cụ đó tự đặt độ phơi sáng.
- Vỏ đã vẽ không có DVL và sonar; vị trí trong `vehicle.yaml` là giả định.
