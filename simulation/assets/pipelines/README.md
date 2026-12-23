# Đường ống, đáy biển và khuyết tật

Bộ sinh này tạo toàn bộ thế giới của mô phỏng: một tuyến ống đơn liên tục (không ngã T/Y), mối hàn,
đáy cát vùi khoảng 25 % chu vi ống, vết nứt, ăn mòn và các vết gây nhiễu. Mọi thứ được tính từ một file
cấu hình (preset) và một số ngẫu nhiên gốc (seed): cùng preset thì ra đúng cùng kết quả.

![Ảnh chụp trong mô phỏng](previews/scene_development.jpg)

*Hàng trên: cảnh `development` khi tắt nước để nhìn rõ vật liệu. Hàng dưới: nước trong, nước ven bờ nhẹ, và cảnh
`pipeline_1000m` ở độ sâu 30 m với đèn của robot.*

## Tạo dữ liệu

```bash
python3 simulation/scripts/generate_pipeline.py --preset development            # 30 m, để phát triển
python3 simulation/scripts/generate_pipeline.py --preset pipeline_1000m --stats # 1 km, cảnh nghiên cứu
```

| Tùy chọn | Ý nghĩa |
|---|---|
| `--preset` | tên file trong `presets/` hoặc đường dẫn tới một file YAML của bạn |
| `--seed N` | thay seed của preset: tuyến ống (nếu là tuyến ngẫu nhiên), đáy biển và toàn bộ khuyết tật khác đi |
| `--out DIR` | thư mục khác (phải cùng ổ đĩa với `simulation/`, vì file `.scn` dùng đường dẫn tương đối) |
| `--force` | tạo lại dù kết quả hiện có vẫn đúng với preset |
| `--stats` | in thống kê: chiều dài, độ vùi, số tam giác, bộ nhớ texture |
| `--workers N` | số tiến trình, tối đa 6 |

Kết quả nằm ở `simulation/assets/pipelines/<tên>/` và **không** đưa lên Git. Cần Python 3.10 trở lên với
numpy, Pillow, PyYAML và OpenCV (`cv2`). Bộ sinh chỉ xóa nội dung của thư mục do chính nó tạo ra.

| File | Nội dung |
|---|---|
| `fragment.xml` | `<looks>` và mọi vật thể tĩnh; `compose_scenario.py` ghép phần này vào file `.scn` |
| `catalog.json` | nhãn gốc: đoạn ống, từng khuyết tật (hình vector, kích thước, vị trí), vết gây nhiễu, độ vùi đo được |
| `centerline.csv` | trục ống: `s,x,y,z,tx,ty,tz,ux,uy,uz,section_id,kind` |
| `meshes/`, `textures/` | file OBJ và PNG |
| `preview_textures.png`, `preview_map.png` | ảnh xem nhanh mọi khuyết tật và bản đồ tuyến |

## Hai cảnh có sẵn (số đo trên kết quả thật)

| | `development` | `pipeline_1000m` |
|---|---|---|
| Chiều dài trục | 30,0 m | 1000,0 m |
| Đoạn thẳng / khuỷu | 3 / 2 (38°, 52°) | 21 / 20 (14° đến 55°) |
| Độ sâu trung bình của đáy | 12 m | 30 m |
| Độ dốc lớn nhất, bán kính cong đứng nhỏ nhất | 0,8°, 395 m | 4,0°, 223 m |
| Khoảng cách nhỏ nhất giữa các phần xa nhau của tuyến | – | 40 m |
| Phần chu vi bị vùi: trung bình (nhỏ nhất – lớn nhất) | 26 % (17 – 34 %) | 25 % (7 – 50 %) |
| Phần tuyến có độ vùi trong khoảng 15 – 35 % | 100 % | 97 % |
| Khuyết tật (nứt + ăn mòn), vết gây nhiễu | 8 + 6, 5 vết | 80 + 80, 53 vết |
| Đoạn ống không có khuyết tật | 2 trên 7 | 107 trên 214 |
| Vật thể, tam giác hiển thị | 65, 34 500 | 945, 427 600 |
| Texture: không nén / `STONEFISH_TEX_COMPRESS=1` | 178 / 100 MiB | 728 / 409 MiB |
| Thời gian tạo với 6 tiến trình (i5-12600K) | khoảng 20 s | khoảng 2 phút |
| Tốc độ vẽ cả cảnh lẫn robot (RTX 4070 SUPER, 1280×720, mức medium) | 223 FPS | 87 FPS |

Bốn chỗ ngắn trên tuyến 1 km cố ý vùi nhiều (46 %, 50 %) hoặc ít (7 %, 8 %), xem `burial.stretches`
trong preset.
Trên máy đích (GTX 1650) thời gian tạo và tốc độ vẽ **chưa được đo**.

![Bản đồ tuyến 1 km](previews/map_pipeline_1000m.png)

## Hình học

- Ống đường kính ngoài 0,5 m. Đoạn thẳng nối với nhau bằng cung tròn bán kính 2,5 m (5 lần đường kính), vòng
  lưới trong khuỷu cách nhau tối đa 3°. Hai đoạn liền kề dùng chung đúng một vòng đỉnh nên không có khe hở.
- Mối hàn nằm ở hai đầu mỗi khuỷu và cách nhau tối đa 12,2 m trên đoạn thẳng. Đai phủ và mối hàn là hình khối
  thật, là chi tiết bình thường của ống, không phải khuyết tật.
- Đáy biển là một lưới kín duy nhất được cắt thành ô. Sát ống, lưới chạy theo ống nên đường tiếp xúc cát – ống
  liền mạch. Độ vùi trong `catalog.json` được đo bằng cách cắt lưới tam giác, không chép lại từ tham số.
- Tọa độ bề mặt: `s` là chiều dài dọc trục (m), `theta` là góc quanh ống, 0° ở đỉnh, +90° ở bên phải khi nhìn
  theo chiều `s` tăng. Hệ tọa độ thế giới là NED (z hướng xuống).
- Lưới va chạm của ống là hình trụ 18 cạnh. Các lớp mỏng (miếng vá, nhãn, mối hàn) dùng chung một khối nhỏ
  giấu trong ống, vì mô phỏng bắt buộc mỗi vật thể phải có lưới va chạm.
- Bên trong ống có một dải ẩn nằm ngay trên mặt cát. Nó chỉ chặn nắng: mô phỏng vẽ bóng nắng bằng mặt sau của vật
  thể, thiếu dải này sẽ có một vệt sáng mảnh lọt qua ống dọc đường tiếp xúc với cát.

## Khuyết tật

![Các miếng vá của cảnh development](previews/defects_development.jpg)

Mỗi khuyết tật được mô tả bằng hình vector tính bằng milimét, sau đó texture và lưới nhãn được dựng từ cùng
hình đó. Vì vậy nhãn phủ đúng phần đã vẽ, kể cả vết nứt rộng 0,3 mm.

| Lớp | Kiểu | Chiều dài: trung vị (giới hạn), mm | Độ mở lớn nhất: trung vị (giới hạn), mm |
|---|---|---|---|
| crack | `hairline` | 85 (20 – 300) | 0,55 (0,3 – 1,0) |
| crack | `longitudinal` | 190 (60 – 900) | 1,6 (0,6 – 6) |
| crack | `circumferential` | 160 (50 – 700) | 1,5 (0,6 – 5) |
| crack | `branched` | 150 (60 – 500) | 1,7 (0,8 – 5) |
| crack | `short` | 38 (20 – 60) | 1,1 (0,5 – 3) |
| crack | `cluster` | 80 (30 – 220), vết dài nhất trong cụm | 0,75 (0,5 – 1,5) |
| corrosion | `localized` | 75 (20 – 260) | – |
| corrosion | `pitting` | 110 (25 – 420), cả cụm | – |
| corrosion | `general` | 330 (160 – 900) | – |
| corrosion | `irregular_patch` | 140 (50 – 600) | – |

- Phân bố là log-chuẩn bị chặn (`SIZE_RULES` trong `scripts/auvsim/defects.py`): khuyết tật nhỏ gặp nhiều hơn. Các
  số này là **giả định thiết kế**, không phải thống kê kiểm tra đường ống thật.
- Vết nứt dài không bao giờ quá mảnh, vì texture phải thể hiện được nó: độ mở nhỏ nhất tăng từ 0,3 mm (vết ngắn hơn
  40 mm) lên 0,9 mm (vết dài hơn 320 mm). Trung vị thực tế của `hairline` vì vậy lớn hơn số trong bảng một chút.
- Ba thành phần của mỗi khuyết tật: `pipe_patch_####` (miếng vá có texture riêng, cao hơn mặt ống 0,4 mm) và
  `crack_####` hoặc `corrosion_####` (lưới nhãn, cao hơn 0,7 mm, cùng texture và cùng tọa độ ảnh nên không làm thay
  đổi hình). Camera phân đoạn nhìn thấy lưới nhãn như một vật thể riêng.
- Nền của miếng vá là phần cắt thật của texture ống, phần vẽ thêm mờ dần về 0 trước mép nên không thấy đường viền.
- Độ phân giải 0,25 – 0,33 mm mỗi điểm ảnh; mịn hơn khi vết nứt hẹp (luôn có ít nhất 3 điểm ảnh ngang vết nứt), thô
  hơn cho mảng ăn mòn lớn (đến khoảng 0,6 mm). Texture tối đa 1024 px mỗi cạnh; vết nứt dài được trải trên nhiều ô
  của cùng một texture.
- Mỗi khuyết tật có `asset_id` và `seed` riêng, không dùng lại texture, để chia tập train/val/test không bị rò rỉ.
- Vết gây nhiễu (`stain_####`): rong, bùn, vệt đen, vết cọ dây. Vết cọ dây cố ý giống vết nứt.
- `visual_only: true`: đây là hình ảnh bề mặt. Không có thông tin về độ sâu hay mức nguy hiểm của kết cấu.

## Tự chỉnh

Chép `presets/development.yaml` thành file mới, đổi `name`, rồi sửa. Ví dụ tuyến 50 m với ba khuỷu:

```yaml
route:
  total_length_m: 50.0          # đoạn thẳng cuối tự co giãn cho đủ chiều dài
  elements:
    - {straight_m: 15.0}
    - {elbow_deg: 25.0}         # > 0: rẽ phải khi nhìn theo chiều ống
    - {straight_m: 12.0}
    - {elbow_deg: -40.0}
    - {straight_m: 8.0}
    - {elbow_deg: 15.0}
    - {straight_m: 10.0}
```

Mô phỏng vẽ mọi vật thể ở mọi khung hình (không loại bỏ vật ngoài tầm nhìn), nên số tam giác là giới hạn chính:
giữ dưới 80 000 cho cảnh ngắn và 450 000 cho cảnh 1 km.

## Kiểm tra

```bash
cd simulation/scripts
python3 -m unittest discover -s tests -p "test_pipeline*.py"
python3 -m unittest discover -s tests -p "test_defects*.py"
```

Các phép thử tạo một ống nhỏ trong thư mục tạm rồi đọc lại file: vòng nối lệch dưới 1 µm, mặt ống kín, pháp
tuyến hướng ra ngoài, độ vùi đo lại trên lưới, khuyết tật không chồng nhau, diện tích nhãn khớp hình vector
trong 3 %, quy tắc điểm ảnh, số tam giác, cùng seed cho cùng `catalog.json`. Nếu hai cảnh có sẵn đã được tạo thì
chúng cũng được kiểm tra.

Vị trí nhãn còn được đo một lần trong mô phỏng (phép đo này không nằm trong bộ kiểm thử tự động): `auv_sim_tool` chụp
cả 160 khuyết tật của `pipeline_1000m` ở cự ly 0,6 m, ảnh nhãn rộng 3600 px; mỗi điểm ảnh nhãn được chiếu ngược lên
mặt ống rồi so với hình vector trong `catalog.json`. Khuyết tật nào cũng có nhãn.

| Trung bình | Điểm ảnh nhãn nằm trong hình vector | khi cho lệch 0,5 mm | Phần hình vector có nhãn | khi cho lệch 1 điểm ảnh nhãn |
|---|---|---|---|---|
| Ăn mòn | 99,7 % | 100 % | 98,6 % | 100 % |
| Vết nứt | 95,1 % | 99,5 % | 81 % | 95 % |

Phần vết nứt không có nhãn là những đoạn hẹp hơn một điểm ảnh của ảnh nhãn.

## Giới hạn đã biết

- Hình dạng, màu sắc và phân bố khuyết tật được chỉnh theo mắt nhìn, chưa đối chiếu với ảnh ống thật.
- Vết nứt hẹp hơn một điểm ảnh của camera (khoảng 1,7 mm ở cự ly 1 m với ảnh 1200 px, góc nhìn 90°) chỉ làm tối
  nhẹ điểm ảnh. Nhãn của vết mảnh nhất có thể đứt thành nét rời dù ảnh nhãn mịn gấp 3 lần ảnh màu; khi cần đường liền
  nét, hãy dùng hình vector trong `catalog.json`.
- Độ nhám bề mặt là một số cho mỗi vật liệu; mô phỏng không có bản đồ độ nhám.
- Kết quả giống hệt nhau trên cùng một máy, với số tiến trình bất kỳ; phiên bản numpy hoặc OpenCV khác có thể cho
  đường viền khác một chút.
