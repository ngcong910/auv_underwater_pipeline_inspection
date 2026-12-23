# Dataset ảnh cặp và nhãn

Mỗi mẫu gồm hai ảnh chụp ở **đúng cùng một tư thế camera**: `degraded` (nước khó nhìn) và `reference` (nước trong,
đủ sáng), kèm nhãn LabelMe, ba mặt nạ và một file metadata. Thư mục này chỉ giữ cấu trúc, **ảnh không đưa lên Git**.
Muốn lưu ở ổ khác thì thêm `--dataset-dir ĐƯỜNG_DẪN` vào mọi lệnh bên dưới.

```
degraded/000001.png                  ảnh suy giảm, PNG 8 bit, 1200 x 800
reference/000001.png                 ảnh tham chiếu, cùng tư thế
annotations/000001.json              nhãn đa giác LabelMe: pipeline, crack, corrosion
masks/000001_{pipeline,crack,corrosion}.png   mặt nạ 0/255
metadata/000001.json                 mọi điều kiện chụp, kiểm tra theo metadata.schema.json
splits/{train,val,test}.txt          chia tập theo đoạn ống, kèm split_report.json
raw/                                 mã vật thể, độ sâu, bản ghi lúc chụp (để tạo lại nhãn, không cần GPU)
runs/                                kế hoạch, cảnh, log và bản sao catalog của mỗi lần chụp
reports/                             kết quả validate_dataset.py
```

## Tạo một bộ dữ liệu

Cần có trước: đường ống đã sinh (`generate_pipeline.py`), file robot (`generate_vehicle.py`) và chương trình
`auv_sim_tool` (xem `simulation/scripts/sim_tool/README.md`). Chạy từ thư mục gốc của repo:

```bash
python3 simulation/scripts/plan_survey.py --scenario pipeline_1000m --samples 400 --out plan.json
python3 simulation/scripts/capture_pairs.py --plan plan.json --dataset-dir /data/pilot
python3 simulation/scripts/split_dataset.py --dataset-dir /data/pilot
python3 simulation/scripts/validate_dataset.py --dataset-dir /data/pilot --require-splits
python3 simulation/scripts/visualize_labels.py --dataset-dir /data/pilot --sheet sheet.jpg --count 12
```

- Chụp bị ngắt giữa chừng thì chạy lại đúng lệnh cũ, mẫu đã xong được bỏ qua. `--dry-run` chỉ kiểm tra đầu vào.
- `--tool FILE` chỉ tới `auv_sim_tool` nếu không nằm trong thư mục build mặc định (hoặc đặt biến `AUV_SIM_TOOL`).
- `--runner "LỆNH"` chèn một lệnh đứng trước chương trình, ví dụ bộ canh VRAM trên máy dùng chung.
- GPU ít bộ nhớ: `--rgb-scale 1 --quality medium`. Ảnh kém mịn hơn, nhãn không đổi.
- Mỗi công cụ có `--help`. Mở nhãn: `labelme annotations/000001.json` (file JSON trỏ tới ảnh bằng đường dẫn tương đối).

| Công cụ | Việc làm |
|---|---|
| `plan_survey.py` | chọn tư thế chụp, không điều khiển robot, không render |
| `capture_pairs.py` | ghép cảnh không có robot, chụp cặp ảnh, gọi bước xuất nhãn |
| `export_annotations.py` | tạo lại mask, LabelMe, metadata từ `raw/` khi đổi quy tắc nhãn |
| `split_dataset.py` | chia train/val/test theo đoạn ống |
| `validate_dataset.py` | kiểm tra toàn bộ, mã thoát khác 0 nếu có lỗi |
| `visualize_labels.py` | ảnh phủ nhãn, bảng ảnh tổng hợp, ảnh phóng to khuyết tật |
| `apply_synthetic_degradation.py` | hậu xử lý nhân tạo, ghi sang thư mục khác |
| `make_shader_overlay.py` | bản sao shader đã sửa định luật giảm sáng của đèn |

## Chọn tư thế chụp

**AUTO_SURVEY** đặt camera của robot vào các tư thế tĩnh hợp lý về vật lý (roll, pitch trong ±4°, hướng bất kỳ), không
mô phỏng chuyển động. Khoảng 60 % mẫu có khuyết tật, 25 % ống lành có mối hàn, khớp nối hoặc vết bẩn, 15 % mẫu âm khó
(chụp gần mối hàn, khớp nối, vết bẩn; đoạn ống vùi sâu; ống ở mép ảnh; không có ống). Camera cách mặt ống 0,7 đến 2,5 m,
góc nhìn so với pháp tuyến tối đa 60°, nhìn từ trên, trái, phải và theo cả hai chiều. Mỗi khuyết tật được chụp từ hai góc
khác nhau nếu số mẫu cho phép, khuyết tật nhỏ có ít nhất một ảnh gần. Tư thế chạm ống, chạm cát, ống kính cách vật khác dưới
0,4 m hoặc gần trùng tư thế trước đều bị loại.

**Lái tay**: node `dataset_recorder` (phím N và C khi lái) ghi tư thế và vận tốc ra file, rồi chụp lại bằng
`plan_survey.py --pose-log FILE`. **Waypoint tự viết**: `--waypoints FILE.csv` với các cột `x,y,z,yaw` hoặc `yaw_deg`, thêm
`--spacing 0.5` để chèn điểm giữa các waypoint.

## Hai ảnh của một cặp

Công cụ chụp đứng yên thời gian mô phỏng, đặt đúng tư thế, rồi render lần lượt từng điều kiện. Hình học, camera và khuyết tật
giống hệt nhau, chỉ nước, ánh sáng và hạt lơ lửng thay đổi. Tư thế đọc lại từ camera được ghi vào metadata cho cả hai ảnh.

| | Ảnh `reference` | Ảnh `degraded` |
|---|---|---|
| Nước | trong (`clear`) | một trong 6 loại, từ `clear` đến `extreme` |
| Mặt trời | thấp (8°), chỉ đủ chiếu nền | theo kiểu chiếu sáng |
| Đèn | hai đèn của robot nhưng 60 000 lm, góc 86° | 3000 lm mỗi đèn, có kiểu lệch và kiểu hẹp |
| Hạt lơ lửng | không | 10 500 đến 30 000 hạt quanh ống kính (trừ nước `clear`) |

Vì sao `reference` không dùng nắng to: ở độ sâu 12 đến 30 m, nước mô phỏng đã hấp thụ hết ánh sáng đỏ nên ảnh chỉ còn một
màu xanh, gỉ sét không còn màu gỉ. Đèn mạnh đặt đúng vị trí đèn của robot cho màu tự nhiên và giữ nguyên hướng bóng đổ như ảnh
`degraded`. Bộ đèn này là dụng cụ của dataset, **không phải** trang bị của robot.

Điều kiện suy giảm được chia đều theo trọng số trong `CONDITION_TABLE` (`auvsim/dataset_capture.py`). Khoảng cách tối đa được
chọn bằng cách xem ảnh render của mọi tổ hợp: xa hơn thì ảnh chỉ còn một màn xám, không học được gì.

| Nước | Kiểu chiếu sáng | Trọng số | Xa nhất |
|---|---|---|---|
| `clear` | `daylight`, `low_ambient`, `very_low_ambient` | 0,6 / 0,8 / 0,8 | – |
| `coastal_mild` | 4 kiểu thường (thêm `uneven_lamps`), `harsh_lamp` | 1 / 0,8 | –, `harsh_lamp` 1,8 m |
| `coastal` | như trên | 1 / 0,8 | 2,2 m, `harsh_lamp` 1,5 m |
| `turbid` | 4 kiểu thường | 1 | 1,5 m |
| `very_turbid` | 4 kiểu thường | 0,8 | 1,2 m |
| `extreme` | 4 kiểu thường | 0,5 | 0,95 m |

Shader gốc của Stonefish viết định luật nghịch đảo bình phương thành `1.0/dist*dist`, luôn bằng 1, nên ánh sáng đèn trên bề mặt
không giảm theo khoảng cách. `capture_pairs.py` dùng bản sao đã sửa đúng hai dòng đó và ghi vào metadata; `--stock-shaders` để
dùng shader gốc. Đo trên cát ở 1, 2, 3 m: shader gốc cho độ sáng 1,00 / 1,04 / 1,00, bản sửa cho 1,00 / 0,33 / 0,16.

## Nhãn

- Mã vật thể được render mịn gấp 3 lần ảnh. Một pixel thuộc một lớp khi ít nhất 1 trong 9 mẫu con trúng lớp đó. Vết nứt
  hẹp hơn 1/3 pixel có thể lọt giữa các mẫu con, nên pixel nằm trên đường tâm **nhìn thấy được** của vết nứt được thêm vào khi
  độ mở chiếu lên ảnh từ 1/9 pixel trở lên.
- Mặt nạ `pipeline` gồm cả vùng nứt và ăn mòn. Các lớp được phép chồng nhau.
- Đa giác đi sát bên trong mép pixel (1/8 pixel). Vì vậy đường chỉ rộng 1 pixel vẫn là đa giác kín có diện tích, không bao giờ
  suy biến thành đoạn thẳng, và bộ chuyển đổi của LabelMe trả lại đúng mặt nạ ban đầu. Đường bao dài được đơn giản hóa khi độ khớp
  (IoU) vẫn từ 0,99 trở lên.
- Mỗi vùng rời là một đa giác. Các đa giác của cùng một khuyết tật có chung `group_id`, tên khuyết tật nằm trong `description`.
  `group_id` 0 là đường ống. LabelMe không có lỗ thủng, nên lỗ được nối với đường bao bằng một khe rộng bằng 0.
- **Không xóa nhãn khó.** Nhãn cho biết khuyết tật ở đâu, còn `visibility` cho biết có nhìn thấy không.

`visibility` đo trên ảnh `degraded`: chênh lệch màu CIELAB (ΔE) giữa khuyết tật và lớp phủ xung quanh, tỉ số chênh lệch trên
nhiễu nền (CNR, sau khi trừ bóng đổ dần đều) và số pixel. Lấy mức xấu nhất đạt điều kiện:

| Mức | ΔE dưới | hoặc CNR dưới | hoặc ít hơn |
|---|---|---|---|
| `not_visible` | 2 | 0,5 | 5 px |
| `barely_visible` | 5 | 1 | 20 px |
| `degraded` | 12 | 2 | 60 px |
| `clear` | – | – | – |

Các ngưỡng này được chỉnh bằng mắt trên ảnh phóng to. Chúng mô tả gần đúng mắt người, không nói gì về khả năng của mạng học sâu.

## Metadata

`metadata.schema.json` mô tả đầy đủ từng trường. Những nhóm chính: tư thế camera và robot, vận tốc (0 với AUTO_SURVEY, lấy từ log khi
lái tay), nước (hệ số hấp thụ, tán xạ), đèn và phơi sáng thật sự dùng, đoạn ống trong ảnh, từng khuyết tật (kích thước thật, khoảng
cách, góc nhìn, phần nhìn thấy, độ rộng theo pixel, độ tương phản ở cả hai ảnh), seed, phiên bản công cụ, và `checks` là kết quả tự
kiểm tra. `degradation.native` liệt kê hiệu ứng do Stonefish render, `degradation.synthetic` là hậu xử lý nhân tạo (rỗng với ảnh gốc).

## Chia tập

Đường ống được cắt thành các khối liền nhau, giữa hai khối bỏ trống một đoạn ống. Mỗi khối thuộc đúng một tập. Mẫu nhìn thấy hai khối
hoặc nhìn thấy đoạn bỏ trống bị loại khỏi `splits/`. `split_dataset.py` báo lỗi nếu hai tập có chung đoạn ống, khuyết tật, texture
khuyết tật hoặc cặp ảnh. Cảnh `development` chỉ dài 30 m nên mọi mẫu vào `train`.

## Suy giảm nhân tạo

Stonefish không có nhòe chuyển động, mất nét và nhiễu cảm biến. `apply_synthetic_degradation.py` thêm chúng vào **bản sao** của ảnh và
ghi từng bước vào `degradation.synthetic`. Đây là hậu xử lý để thử độ bền của thuật toán, **không phải** mô hình tạo ảnh dưới nước đã
được kiểm chứng.

## Bộ thử `pilot_v1`

400 mẫu trên ống 1 km, chụp ngày 23/12/2026 trong khoảng 7 phút với RTX 4070 SUPER. Ảnh không nằm trong git; 12 mẫu xem trước ở
`preview/pilot_v1_sheet.jpg` (mỗi mẫu: ảnh suy giảm, ảnh tham chiếu, nhãn). `validate_dataset.py` đạt: 0 lỗi, 0 ảnh trùng, 0 rò rỉ.

| Đại lượng | Kết quả |
|---|---|
| Loại mẫu | 240 có khuyết tật, 100 ống thường, 60 mẫu dễ nhầm (mối hàn, khớp nối, vết bẩn, ống bị vùi, ống ở mép ảnh, không có ống) |
| Nhãn khuyết tật | 212 vết nứt, 250 vùng ăn mòn, từ 150 khuyết tật khác nhau |
| Chia tập | train 290, val 49, test 58; 3 mẫu bị loại vì thấy hai khối ống |
| Lệch giữa hai ảnh của một cặp | trung vị 0,03 pixel, lớn nhất 0,33 pixel (đo được ở 387 cặp) |
| Nhãn lệch so với khuyết tật chiếu lên ảnh | trung vị 0,03 pixel, lớn nhất 0,35 pixel |
| Đa giác so với mặt nạ (IoU) | thấp nhất 0,990 |
| Độ rộng vết nứt trên ảnh | trung vị 0,15 pixel, lớn nhất 2,2 pixel |
| Độ nhìn thấy | `clear` 25, `degraded` 94, `barely_visible` 89, `not_visible` 254 |

Hơn một nửa số nhãn là `not_visible` trong ảnh suy giảm: khuyết tật ở xa, vết nứt quá mảnh hoặc nước quá đục. Khi huấn luyện hoặc
chấm điểm hãy lọc theo `visibility`, nếu không Recall sẽ thấp vì những khuyết tật mà ảnh không chứa thông tin.

## Bộ chụp gần `closeup_v1`

Dùng khi cần nhìn rõ vết nứt. Cùng đường ống và điều kiện nước, nhưng camera cách ống 0,5 đến 1,0 m và ống kính hẹp 50°
(`rig_closeup/camera.csv`; đây là **ống kính giả định**, robot trong mô phỏng vẫn dùng góc 90°):

```bash
python3 simulation/scripts/plan_survey.py --scenario pipeline_1000m --samples 300 --seed 2 --distance 0.5 1.0 \
    --rig simulation/vehicles/auv_white/rig_closeup --out closeup.json
python3 simulation/scripts/capture_pairs.py --plan closeup.json --rig simulation/vehicles/auv_white/rig_closeup \
    --dataset-dir /data/closeup
```

| | `pilot_v1` (90°, 0,7–2,5 m) | `closeup_v1` (50°, 0,5–1,0 m) |
|---|---:|---:|
| Mẫu | 400 | 300 |
| Nhãn vết nứt | 212 | 104 |
| Độ rộng vết nứt, trung vị | 0,15 pixel | 0,72 pixel |
| Vết nứt `clear` hoặc `degraded` | 56 (26 %) | 93 (89 %) |
| Ăn mòn `clear` hoặc `degraded` | 63/250 (25 %) | 83/92 (90 %) |

Hai bộ chụp **cùng một đường ống và cùng các khuyết tật**: không được dùng bộ này để kiểm thử mô hình đã học trên bộ kia.

## Giới hạn cần nhớ

- Đây là ảnh mô phỏng. Kết quả trên bộ dữ liệu này không chứng minh thuật toán chạy được ngoài biển.
- Nước đồng nhất, tán xạ một lần, hạt lơ lửng chỉ có một loại. Không có nhòe, nhiễu cảm biến hay méo ống kính.
- Khuyết tật là hình ảnh bề mặt, không có thông tin độ sâu hay mức nguy hiểm.
- Camera 1200 x 800, góc rộng 90°: ở 1 m, 1 mm chỉ bằng 0,6 pixel. Phần lớn vết nứt hẹp hơn một pixel, đúng như thực tế với camera này.
