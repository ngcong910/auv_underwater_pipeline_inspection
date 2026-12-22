# Nguồn Dữ Liệu Sử Dụng & Danh Sách Dataset Công Khai Đề Xuất (Đợt 2)

Tài liệu này tuân thủ nghiêm ngặt mục **§5B.3** và **§7**: phân biệt rạch ròi giữa dữ liệu **tự sinh cục bộ** và các **bộ dữ liệu công khai ngoài đời thật** (chỉ tải về sau khi có sự đồng ý của người dùng).

---

## 1. Dữ liệu Đã Sinh & Đang Sử dụng Cục bộ

| Tên dataset | Đường dẫn | Nguồn / Cơ chế sinh | Dung lượng / Số lượng | Phân chia tập | Ghi chú & Sửa đổi |
|---|---|---|---|---|---|
| **MOLA Pipeline v2 (`pipeline_v2`)** | `datasets/pipeline_v2` (NTFS junction -> `E:\mola_datasets\pipeline_v2`) | Tự sinh từ Stonefish 1.6 (`pipeline_network.scn` + `defect_gallery.scn`) với camera màu RGB `1200x800`, `SegmentationCamera` 16-bit, `DepthCamera` 16-bit (mm), 264 cá chuyển động, 4 mức độ đục Jaffe-McGlamery + bùn bốc lên | `>= 20.000` ảnh duy nhất, 9 lớp chuẩn (`pipe` + 8 lớp khuyết tật), 200 ảnh xem trước | Tách nghiêm ngặt theo nhánh & giá thử nghiệm (Zero Leakage): `main` & giá `0..21` -> train; `branch_t` & giá `22..25` -> val; `branch_y` & giá `26..29` -> test | Không rò rỉ khung hình; băm cảm nhận `dHash + FNV` lọc trùng |
| **Bộ cặp S1–S4 (Đợt 1 / Đợt 2)** | `datasets/paired_s1_s4/` | `pipeline_inspection.scn` / `pipeline_network.scn` (`--collect-dataset`) | Cặp 4 mức Jerlov `(0.15, 0.45, 0.78, 0.96)` tại cùng pose | Train / Val / Test | Dùng kiểm định hồi phục màu / độ đục |
| **Bộ thử nghiệm lệch miền quang học (`real_optical_proxy`)** | `datasets/imported/real_optical_proxy` | Tự sinh ngoài Stonefish (`tools/gen_optical_proxy_benchmark.py`: dò tia hình trụ, caustics, lệch sắc, nhiễu CMOS) rồi nhập qua `tools/import_dataset.py` | 900 ảnh (`640x420`, 15 cụm địa điểm `site00..14`) | Tách theo cụm địa điểm (`train/val/test`, 0 rò rỉ) | **Đánh dấu rõ là bộ proxy quang học cục bộ** dùng cho thí nghiệm 4 cấu hình (§5B.4) khi chưa tải dataset thật bên ngoài |
| **Bộ kiểm thử đa định dạng nhập (`test_yolo_zip`, `test_coco`, `test_voc`, `test_mask_png`, `test_class_folder`, `test_inbox_pseudo`)** | `datasets/imported/test_*` | Sinh tự động bởi `tools/test_import_formats.py` kèm hộp lỗi & ảnh trùng có chủ đích | Tập nhỏ kiểm thử hồi quy | Nhóm độc lập + `pseudo_labels_unreviewed/` | Kiểm chứng sạch sẽ 6 định dạng + gán nhãn nháp chưa duyệt |

---

## 2. Danh sách Dataset Công Khai Đề Xuất (Chờ Người Dùng Phê Duyệt Tải Về — §5B.3)

Theo nguyên tắc **"Không tải dataset khi chưa có sự đồng ý"**, các bộ dữ liệu thực tế dưới đây **CHƯA được tải về tự động**. Nếu bạn đồng ý cho phép tải bộ nào, chỉ cần chạy hoặc yêu cầu tải bộ tương ứng rồi đưa thẳng vào `tools/import_dataset.py`:

| STT | Tên Dataset | Bài báo / Nguồn gốc đã xác minh | Số lượng & Nội dung | Giấy phép | Link / DOI | Phù hợp cho mục đích |
|---:|---|---|---|---|---|---|
| 1 | **SubPipe** (Álvarez-Tuñón et al., 2024) | *SubPipe: A Submarine Pipeline Inspection Dataset for Segmentation and Visual-inertial Localization* (OCEANS 2024) | 5 chuỗi video (~7–9 phút/chuỗi); bản đầy đủ ~80 GB (`.zip` ~39 GB), *SubPipeMini* ~12 GB, *SubPipeMini2* ~16 GB; có mask phân đoạn ống & dữ liệu quán tính | **CC BY 4.0** (thân thiện thương mại/nghiên cứu) | `10.1109/OCEANS51537.2024.10682150`, Zenodo `10.5281/zenodo.10053564`, `https://arxiv.org/abs/2401.17907` | Kiểm thử & fine-tune **phân đoạn đường ống dưới nước thật** & định vị VIO |
| 2 | **TrashCan 1.0** (Hong et al., 2020) | *TrashCan: A Semantically-Segmented Dataset towards Visual Detection of Marine Debris* (JAMSTEC / Univ. of Minnesota DRUM) | 7.212 ảnh thật từ ROV dưới biển sâu, nhãn hộp + phân đoạn các vật thể rác/kim loại/cấu trúc | **Miễn phí cho giảng dạy & nghiên cứu học thuật** (cần xin phép JAMSTEC nếu dùng thương mại) | `10.13020/g1gx-y834`, `https://arxiv.org/abs/2007.08097` | Kiểm thử false-positive / dị vật & sinh vật đáy trên nền bùn sâu |
| 3 | **SUIM** (Islam et al., 2020) | *Semantic Segmentation of Underwater Imagery: Dataset and Benchmark* (IROS 2020) | ~1.635 ảnh (1.525 train/val + 110 test), mask 8 lớp (robot, san hô, cá, nền đáy...) | **MIT License** | `https://arxiv.org/abs/2004.01241` | Đánh giá phân đoạn vật cản / thợ lặn / cá ngoài môi trường thực |
| 4 | **DeepFish** (Saleh et al., 2020) | *A Realistic Fish-Habitat Dataset to Evaluate Algorithms for Underwater Visual Analysis* (*Scientific Reports*) | Hàng nghìn khung hình cá biển nhiệt đới nhiều độ đục/ánh sáng (~7,1 GB cả phần bổ sung) | **CC BY 4.0** | `10.1038/s41598-020-71639-x` | Bổ sung mẫu né/nhận diện đàn cá thật |
| 5 | **UIEB** (Li et al., 2019) | *An Underwater Image Enhancement Benchmark Dataset and Beyond* (*IEEE TIP*) | 950 ảnh thật dưới nước (890 cặp + 60 ảnh cực khó), ~1,4 GB tổng | **Chỉ dùng cho nghiên cứu phi thương mại / học thuật** | `10.1109/TIP.2019.2955241` | Đánh giá mô hình khử đục & cân bằng màu dưới nước thật |
| 6 | **Brackish** (Pedersen et al., 2019) | *Detection of Marine Animals in a New Underwater Dataset with Varying Visibility* (CVPRW 2019) | Chuỗi ảnh nước lợ đục cao tại eo biển Limfjorden (cá, sứa, cua...) | Cần kiểm tra điều khoản cụ thể tại trang dataset Đại học Aalborg trước khi phân phối lại | CVPRW 2019 Open Access (`aau.dk`) | Thử nghiệm nhận diện sinh vật trong nước rất đục |
| 7 | **Sewer-ML** (Haurum & Moeslund, 2021) | *Sewer-ML: A Multi-Label Sewer Defect Classification Dataset and Benchmark* (CVPR 2021) | 1,3 triệu ảnh nội soi ống công nghiệp, 17 nhãn khuyết tật (nứt, rễ, gãy mối nối...) | **CC BY-NC-SA 4.0** (phi thương mại) | `10.1109/CVPR46437.2021.01325`, `https://arxiv.org/abs/2103.10895` | Học chuyển giao đa dạng hình thái vết nứt & hư hại mối nối ống |
