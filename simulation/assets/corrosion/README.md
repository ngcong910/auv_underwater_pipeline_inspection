# Thư viện ăn mòn mẫu

Các cảnh mô phỏng **không** đọc thư mục này: mỗi tuyến ống tự vẽ khuyết tật riêng trong
`../pipelines/<tên>/textures/`, không dùng lại texture. Thư mục này dành cho việc xem mẫu hoặc thử nghiệm riêng.

```bash
python3 simulation/scripts/generate_pipeline.py --library corrosion --count 4
```

Lệnh trên tạo `generated/` (không đưa lên Git): với mỗi kiểu (`localized`, `pitting`, `general`,
`irregular_patch`) có `--count` mẫu. Tên file giống thư viện vết nứt; file JSON chứa các đường viền kín tính bằng
mm, `hole: true` là lỗ (phần lớp phủ còn nguyên bên trong vùng gỉ).

Định nghĩa các kiểu và kích thước: [`../pipelines/README.md`](../pipelines/README.md).
