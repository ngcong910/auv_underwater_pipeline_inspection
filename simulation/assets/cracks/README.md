# Thư viện vết nứt mẫu

Các cảnh mô phỏng **không** đọc thư mục này: mỗi tuyến ống tự vẽ khuyết tật riêng trong
`../pipelines/<tên>/textures/`, không dùng lại texture. Thư mục này dành cho việc xem mẫu hoặc thử nghiệm riêng.

```bash
python3 simulation/scripts/generate_pipeline.py --library cracks --count 4
```

Lệnh trên tạo `generated/` (không đưa lên Git): với mỗi kiểu (`hairline`, `longitudinal`, `circumferential`,
`branched`, `short`, `cluster`) có `--count` mẫu, mỗi mẫu gồm

| File trong `generated/assets/` | Nội dung |
|---|---|
| `<kiểu>_<seed>_albedo.png`, `_normal.png` | màu và bản đồ pháp tuyến |
| `<kiểu>_<seed>_mask.png` | phần khe nứt được phủ, 0 – 255 |
| `<kiểu>_<seed>.json` | đường gãy và độ mở tính bằng mm, `texel_mm`, vị trí gốc tọa độ trong ảnh |

`generated/preview.png` là ảnh xem nhanh. Định nghĩa các kiểu và kích thước: [`../pipelines/README.md`](../pipelines/README.md).
