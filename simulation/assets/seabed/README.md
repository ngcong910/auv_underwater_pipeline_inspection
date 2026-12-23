# Vật liệu đáy biển mẫu

Đáy biển của mỗi cảnh (lưới, texture cát, vài hòn đá và bụi cỏ biển) được tạo cùng tuyến ống trong
`../pipelines/<tên>/`. Thư mục này chỉ để xem hoặc dùng lại vật liệu một cách riêng lẻ:

```bash
python3 simulation/scripts/generate_pipeline.py --library seabed --count 4
```

Lệnh trên tạo `generated/assets/` (không đưa lên Git): texture lặp liền mạch của cát (2,4 m mỗi ô), đá (0,5 m) và cỏ
biển, cùng `--count` lưới đá và lưới cỏ biển dạng OBJ. Mật độ vật thể trong cảnh chỉnh bằng `clutter: none | minimal`
trong preset.
