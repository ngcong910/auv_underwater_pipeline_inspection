# Thư mục đặt mô hình đã huấn luyện

Hiện **chưa có mô hình nào** trong repo. Khi chưa có, `perception_node` vẫn chạy bình thường, không xuất kết quả giả và ghi rõ `no trained model loaded` trong topic `/auv/perception/status`.

File mô hình thường rất nặng nên git bỏ qua mọi thứ trong thư mục này, trừ file hướng dẫn này.

## Mỗi mô hình gồm hai file cùng tên

| File | Nội dung |
|---|---|
| `pipe_seg_v1.onnx` | Trọng số mô hình, chép từ Google Colab về |
| `pipe_seg_v1.yaml` | File mô tả, do bạn viết theo mẫu bên dưới |

Tên file mô tả (bỏ đuôi `.yaml`) chính là tên mô hình dùng trong `config/perception.yaml`.

## Mẫu file mô tả

```yaml
task: pipeline_segmentation        # việc mô hình làm, xem bảng dưới
architecture: unet_mobilenet_v2    # tên kiến trúc mạng

checkpoint:
  file: pipe_seg_v1.onnx           # tên file trọng số trong cùng thư mục
  format: onnx                     # onnx, torchscript, torch_state_dict, tensorrt hoặc tflite
  # architecture_code: my_nets.unet:UNet   # bắt buộc với torch_state_dict
  # sha256: 9f86d081...            # không bắt buộc, dùng để phát hiện file hỏng hoặc chép nhầm

input:
  width: 640                       # kích thước ảnh đưa vào mạng
  height: 448
  channels: rgb                    # rgb, bgr hoặc gray
  layout: nchw                     # nchw (PyTorch) hoặc nhwc (TensorFlow)
  dtype: float32                   # float32, float16 hoặc uint8

normalisation:                     # giá trị = (điểm ảnh 0..255 / scale - mean) / std
  scale: 255.0
  mean: [0.485, 0.456, 0.406]      # mỗi kênh màu một số, đúng như lúc huấn luyện
  std: [0.229, 0.224, 0.225]

classes: [background, pipeline]    # tên lớp theo đúng thứ tự chỉ số 0, 1, 2...

output:
  format: segmentation_logits      # ý nghĩa của tensor đầu ra, xem bảng dưới
  postprocessing: argmax over the class axis, then nearest-neighbour resize to the picture

notes: trained on pilot_v1, epoch 80   # không bắt buộc
```

| `task` | Mô hình dùng để làm gì | `classes` phải có | `output.format` |
|---|---|---|---|
| `image_enhancement` | Tăng cường ảnh trước khi nhận dạng | không khai báo mục này | `image_0_to_1`, `image_minus1_to_1`, `image_0_to_255` |
| `pipeline_segmentation` | Tách vùng đường ống | `pipeline` | `segmentation_logits`, `segmentation_probabilities`, `segmentation_labels` |
| `defect_detection` | Tìm vết nứt, ăn mòn | `crack` hoặc `corrosion` | ba loại `segmentation_*`, `boxes_xyxy_score_class`, `yolo_raw` |

Lưu ý về định dạng trọng số: `torch_state_dict` chỉ chứa các con số, không chứa mạng. Muốn chạy được phải có thêm mã Python dựng lại đúng kiến trúc đó, vì vậy cần khai báo `architecture_code` dạng `module:Class`. Xuất sang ONNX thì không cần bước này.

## Các bước đưa mô hình vào chạy

1. Chép hai file vào thư mục này.
2. Viết phần chạy mô hình: lớp `InferenceBackend` trong `auv_perception/inference.py`. Phần này là bài làm của sinh viên nên hiện chỉ có khung. Thư viện bạn chọn (ví dụ ONNX Runtime) cần được thêm vào `package.xml`.
3. Build lại để file được chép sang thư mục cài đặt, rồi nạp lại môi trường:

   ```bash
   cd ros2_ws
   colcon build --packages-select auv_perception
   source install/setup.bash
   ```

   Nếu không muốn build lại mỗi lần đổi mô hình, trỏ thẳng tham số `inference.weights_dir` tới thư mục chứa mô hình.
4. Muốn lấy vùng đường ống từ mô hình thay cho thị giác cổ điển, đặt `mask_source: model` trong `config/perception.yaml`.
5. Có nhiều mô hình cho cùng một việc thì chọn bằng `inference.enhancement_model`, `inference.pipeline_model` hoặc `inference.defect_model`.

## Kiểm tra

```bash
ros2 topic echo --once /auv/perception/status
```

Mục `perception/model/...` cho biết mô hình đã nạp hay chưa. Nếu chưa, dòng đó nêu lý do: thiếu file, sai tên mục trong file mô tả, sai mã `sha256`, hoặc `InferenceBackend` chưa được viết. Khi mô hình đã chạy, cùng mục này có độ trễ (`latency_ms`) và độ tin cậy (`confidence`).

Chỉ nạp mô hình do nhóm tự huấn luyện hoặc lấy từ nguồn tin cậy: file `.pt` và `.pth` có thể chứa mã độc chạy ngay khi mở.
