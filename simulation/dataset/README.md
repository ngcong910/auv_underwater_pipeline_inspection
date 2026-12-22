# Dataset

Thư mục này chỉ giữ cấu trúc; **ảnh không được đưa lên git**. Muốn lưu ở ổ khác thì truyền `--dataset-dir` cho các công cụ trong `simulation/scripts/`.

```
degraded/000001.png                 ảnh dưới nước bị suy giảm
reference/000001.png                cùng tư thế camera, nước trong, đủ sáng
annotations/000001.json             nhãn đa giác LabelMe (pipeline, crack, corrosion)
masks/000001_pipeline.png           mặt nạ nhị phân từng pixel
masks/000001_crack.png
masks/000001_corrosion.png
metadata/000001.json                tư thế, nước, đèn, dòng chảy, độ khả kiến, seed, native/synthetic
splits/{train,val,test}.txt         chia theo đoạn ống và mẫu lỗi, không chia ngẫu nhiên theo ảnh
```
