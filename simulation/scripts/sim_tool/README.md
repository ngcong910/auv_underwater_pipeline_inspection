# auv_sim_tool

Chương trình C++ nhỏ chạy trực tiếp trên thư viện Stonefish 1.6, không cần ROS 2 và **không có bất kỳ bộ điều khiển nào**.

| Lệnh | Việc làm | Cần card đồ hoạ |
|---|---|---|
| `dynamics` | Chạy hở vòng một robot, ghi log CSV: tư thế, vận tốc, lực từng thruster, cảm biến | Không |
| `capture` | Chụp ảnh cặp (nhiều điều kiện nước/ánh sáng tại đúng một tư thế), mặt nạ phân đoạn và độ sâu | Có |
| `bench` | Đo tốc độ vẽ, hệ số thời gian thực, số khung hình của từng camera/sonar | Có |
| `view` | Mở một kịch bản trong cửa sổ để xem, robot tắt máy và trôi tự do | Có |

Gõ `auv_sim_tool --help` để xem đủ tuỳ chọn. Đơn vị là SI, góc tính bằng radian, hệ toạ độ NED (z hướng xuống), thân robot FRD.

## Biên dịch

Ubuntu 26.04 (cài Stonefish vào `simulation/stonefish/install` trước):

```bash
cmake -S simulation/scripts/sim_tool -B simulation/scripts/sim_tool/build -DCMAKE_BUILD_TYPE=Release
cmake --build simulation/scripts/sim_tool/build -j4
```

Windows (MSYS2 UCRT64 có `g++`, `cmake`, `ninja`, `SDL2`, `freetype`, `dlfcn`). Hai lệnh đầu biên dịch thư viện Stonefish của repo, chỉ cần làm một lần:

```powershell
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
cmake -G Ninja -C simulation/scripts/sim_tool/windows/stonefish.cmake -S simulation/stonefish -B simulation/stonefish/build
cmake --build simulation/stonefish/build --target Stonefish_test -j4
cmake -G Ninja -S simulation/scripts/sim_tool -B simulation/scripts/sim_tool/build
cmake --build simulation/scripts/sim_tool/build -j4
```

Nếu đã có bản Stonefish biên dịch ở chỗ khác thì thêm `-DSTONEFISH_WIN_DIR=<thư mục chứa build/libStonefish_test.dll>` vào lệnh thứ ba. ROS 2 của đề tài chạy trên Ubuntu; bản Windows chỉ dùng cho công cụ này.

Trên Windows các DLL cần thiết được chép cạnh file `.exe`, nên chạy được từ cửa sổ lệnh bất kỳ. Nếu máy có zlib thì ảnh PNG được nén nhanh hơn; không có vẫn chạy.

Kiểm tra nhanh trên máy của bạn (tự tạo cảnh thử, chạy `dynamics` và `capture`, so với đáp án tính bằng công thức):

```bash
python3 simulation/scripts/sim_tool/selftest.py --tool simulation/scripts/sim_tool/build/auv_sim_tool
```

## Xem mô phỏng không cần ROS 2: `view`

```bash
# Ubuntu
simulation/scripts/sim_tool/build/auv_sim_tool view --data simulation --scenario scenarios/development.scn
```

```powershell
# Windows
simulation\scripts\sim_tool\build\auv_sim_tool.exe view --data simulation --scenario scenarios/development.scn
```

Góc nhìn đầu tiên được chọn sao cho thấy cả robot và ống. Nước đục thì ống ở xa có thể không hiện: thêm `--jerlov 0.05` để xem bằng nước trong (chỉ đổi trong cửa sổ này, không sửa file). `--follow auv` để khung hình bám theo robot, hoặc tự đặt bằng `--eye x,y,z --target x,y,z`. Chuột phải xoay, chuột giữa kéo, con lăn đổi khoảng cách, phím K hiện danh sách phím, Esc để thoát.

Robot không nhận lệnh nào: nó nổi, nghiêng và trôi theo dòng chảy như tàu thật khi tắt máy.

## Thử động lực học: `dynamics`

```bash
auv_sim_tool dynamics --data simulation --scenario scenarios/development.scn --out surge.csv \
    --schedule surge_schedule.csv --duration 20 --info vehicle_info.json
```

- `--schedule`: CSV có tiêu đề `t,u1,...,u8`, lệnh thruster chuẩn hoá trong [-1, 1], giữ nguyên từ thời điểm `t` tới dòng sau. Không có file này thì mọi thruster bằng 0.
- `--send once` chỉ gửi lệnh lúc dòng lịch bắt đầu, dùng để thử watchdog của thruster. Mặc định `continuous` gửi lại ở mỗi bước.
- `--currents 1` bật dòng chảy khai báo trong kịch bản (Stonefish mặc định tắt).
- Cột log: `t,x,y,z,roll,pitch,yaw` (gốc thân robot trong NED), `u,v,w,p,q,r` (trong hệ thân, tại gốc thân), `sp` lệnh đang có hiệu lực trong [-1, 1] (về 0 khi watchdog ngắt), `om` tốc độ rotor (rad/s, mang dấu âm với cánh trái khi lệnh dương), `th` lực dọc trục +X của thruster (N), `tq` mô-men phản lực (N m), rồi tới IMU, áp suất, DVL. Cảm biến không có trong kịch bản thì ô để trống.
- `--info` ghi JSON: khối lượng, added mass, quán tính, thể tích, trọng tâm, tâm nổi, hệ số cản từng phần, **bảng lực cản theo vận tốc** tính bằng chính hàm của thư viện, danh sách thruster và dòng chảy.
- Đèn, camera và sonar trong kịch bản được bỏ qua vì Stonefish không cho dùng khi không có OpenGL. Chạy với bước cố định, không theo thời gian thực: cùng lệnh thì ra đúng cùng một file (nhiễu cảm biến lấy từ `--noise-seed`).

## Chụp ảnh cặp: `capture`

```bash
auv_sim_tool capture --data simulation --scenario scenarios/generated/survey.scn --jobs jobs.csv --conditions conditions.csv \
    --camera simulation/vehicles/auv_white/rig/camera.csv --lamps simulation/vehicles/auv_white/rig/lamps_boom.csv \
    --out /path/to/raw --rgb-scale 2 --label-scale 3
```

Robot, vật thể động và cảm biến của kịch bản được bỏ qua; công cụ tự đặt camera và đèn vào đúng vị trí trên thân robot. Không có luồng vật lý và thời gian mô phỏng đứng yên ở 0, nên giữa hai điều kiện chỉ nước, ánh sáng, hạt và phơi sáng thay đổi.

### File vào

| File | Cột |
|---|---|
| `jobs.csv` | `sample_id,x,y,z,roll,pitch,yaw,conditions` — tư thế **thân robot**; `conditions` là danh sách tên cách nhau bằng dấu `\|` |
| `conditions.csv` | `name,jerlov,particles,sun_azimuth_deg,sun_elevation_deg,exposure_ev,settle_frames,exposure_mode,exposure_value` |
| `camera.csv` | một dòng `width,height,hfov_deg,x,y,z,roll,pitch,yaw,near,far` — khung quang học (x phải, y xuống, z tới trước) đặt trong hệ thân |
| `lamps.csv` | `name,x,y,z,roll,pitch,yaw,radius_m,cone_deg,lumens,color_temperature_k` — đèn chiếu theo trục +Z của khung đèn |

- `jerlov`: 0 đến 1. Giá trị -1 = vẽ không có nước (không hấp thụ, không tán xạ, ánh sáng như trên cạn).
- `particles`: tỉ lệ 0 đến 1 của `--particle-count`. Mỗi tư thế có một bố trí hạt riêng, lấy hạt giống từ chính tư thế đó, nên cùng tư thế luôn ra cùng ảnh; mọi điều kiện của một tư thế dùng chung các hạt.
- `exposure_mode`: `auto` = phơi sáng tự động **đã hội tụ**, có giới hạn khuếch đại 0,0004 của thư viện (nước đục và tối sẽ ra ảnh tối); `capped` = phơi sáng tự động nhưng giới hạn khuếch đại là `exposure_value` (có thể thấp hoặc cao hơn 0,0004); `fixed` = đúng `exposure_value`. `exposure_ev` cộng thêm vào cả ba.
- `settle_frames`: để 0. Số dương = chờ đúng bấy nhiêu khung hình như camera đang chạy (dùng để đối chiếu).

### File ra (trong `--out`)

| File | Nội dung |
|---|---|
| `<điều kiện>/<sample_id>.png` | Ảnh RGB 8 bit, kích thước `width × rgb-scale` |
| `labels/<sample_id>.png` | Mã vật thể = 256·R + G, 0 = nền; kích thước `width × label-scale`, không có hạt |
| `depth/<sample_id>.png` | Độ sâu dọc trục quang = (65536·R + 256·G + B) / 10000 mét, 0 = không có vật trong `--depth-max` |
| `objects.csv` | `object_id,entity_name` |
| `capture_log.csv` | Một dòng cho mỗi ảnh RGB: số khung đã vẽ, cờ hội tụ, chênh lệch khi vẽ lại, độ sáng trung bình, phơi sáng thật sự dùng (`exposure_used`) và giá trị hội tụ (`exposure_auto`), nước và mặt trời đọc lại từ thư viện, tư thế yêu cầu, vị trí và ma trận xoay camera đọc lại từ cảm biến (`cam_r..` đưa từ khung camera về NED) |
| `capture_info.json` | Nội tham số camera, cách mã hoá, chất lượng vẽ, thư mục shader, card đồ hoạ |

### Vì sao ảnh đã hội tụ

Phơi sáng tự động của Stonefish chỉ tiến 10 % mỗi khung hình nên bộ thu ảnh cũ (chờ 4 khung) cho ảnh sai độ sáng. Ở đây giá trị hội tụ được tính trực tiếp: đặt phơi sáng lưu trữ về 0, vẽ một khung, thư viện ghi lại đúng 0,1 × giá trị đích. Sau đó ảnh được dựng lại từ chính khung HDR đó, rồi vẽ thêm một khung nữa để chắc chắn ảnh không còn thay đổi (cột `frame_difference`; tắt bằng `--no-verify`). Kết quả so với cách chờ 200 khung nằm ở mục [Kết quả đã đo](#kết-quả-đã-đo).

Khung đầu tiên của mỗi tư thế chỉ dùng cho mặt nạ và độ sâu, vì bóng của đèn chiếu trong Stonefish trễ một khung sau khi đèn di chuyển.

### Chia nhỏ và chạy tiếp

`--start-index N --limit M` xử lý các dòng N đến N+M-1 của `jobs.csv` (dòng đầu là 0). Với N > 0 file `capture_log.csv` được ghi nối tiếp. Mã thoát khác 0 nếu có mẫu nào hỏng.

`--render-radius 25` chỉ vẽ vật thể tĩnh trong bán kính 25 m quanh camera (mặt phẳng và địa hình luôn được vẽ), vì Stonefish không tự loại vật ở ngoài khung hình. Khi bắt đầu, công cụ in lượng bộ nhớ đồ hoạ cần dùng và dừng với thông báo rõ ràng nếu không đủ.

Công suất đèn không đổi được khi đang chạy, nên mỗi bộ đèn cần một lần chạy riêng.

## Đo tốc độ: `bench`

```bash
auv_sim_tool bench --data simulation --scenario scenarios/development.scn --duration 15 --quality medium --width 1280 --height 720
```

In đúng một dòng JSON ra stdout: `fps_mean`, `fps_min` (thấp nhất trong 1 giây bất kỳ), `real_time_factor`, số khung và tần số của từng camera/sonar, card đồ hoạ. Ba mức chất lượng giống hệt `stonefish_ros2`.

## Ghi chú

- Nhật ký của thư viện đi ra stderr, kết quả của công cụ đi ra stdout.
- Đường dẫn bên trong `.scn` tính từ `--data`. `--scenario` tính từ thư mục hiện tại hoặc từ `--data`.
- `STONEFISH_SHADER_PATH` chọn thư mục shader khác. Nếu bản thư viện đang dùng không hỗ trợ biến này, công cụ báo lỗi thay vì lặng lẽ dùng shader gốc.
- `capture` tự bật `STONEFISH_TEX_DEDUP=1` và `STONEFISH_TEX_LAZY=1` nếu bạn chưa đặt (tiết kiệm bộ nhớ đồ hoạ, ảnh không đổi).

## Kết quả đã đo

`selftest.py`, Windows 11, RTX 4070 SUPER, ngày 23/12/2026: 18/18 kiểm tra đạt.

| Kiểm tra | Kết quả |
|---|---|
| Vật nổi tự do so với công thức một chiều | lệch nhiều nhất 0,47 mm trong 20 s |
| Tiến đều: lực đẩy bằng lực cản | 10,255 N và 10,255 N ở 0,474 m/s |
| Watchdog 0,5 s | lệnh gửi lúc 1,00 s, thruster ngắt sau 1,49 s |
| Tư thế camera yêu cầu và đọc lại | lệch 4,2 × 10⁻¹⁰ m |
| Độ sâu đáy biển | 99 % điểm ảnh trong khoảng 0,53 mm |
| Chụp lại cùng tư thế, xen tư thế khác, có hạt | file giống hệt |
| Phơi sáng tính trực tiếp so với chờ 200 khung | lệch tương đối dưới 10⁻⁶, ảnh lệch dưới 0,0001 mức xám |

Chưa đo trên GTX 1650. Trên máy đó hãy chạy `selftest.py` rồi `python3 simulation/scripts/benchmark_simulator.py`.
