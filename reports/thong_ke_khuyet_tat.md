# Thống kê Khuyết tật Thủ tục (Giai đoạn 2 & 2B)

- **Tổng khuyết tật cảnh `pipeline_network` (`atlas`):** **360** (ngưỡng >= 300) + **120 mẫu gây nhiễu** (ngưỡng >= 100).
- **Tổng khuyết tật cảnh `defect_gallery.scn`:** **1200** (ngưỡng >= 1000).
- **Thư viện texture decal (>= 1024 px RGBA + normal map):** **360 biến thể** (`45` biến thể/nhóm, ngưỡng >= 40).

## Bảng phân bố theo Bảng 2B (Nhóm x Trường hợp x Mức độ)

| Nhóm | Case Key | Mô tả trường hợp | Network (Nhẹ/Vừa/Nặng = **Tổng**) | Gallery (Nhẹ/Vừa/Nặng = **Tổng**) | Đạt ngưỡng? |
|---|---|---|---:|---:|:---:|
| `crack` | `crack_longitudinal` | Nứt dọc trục ngắn / dài (>1m) / nứt tóc | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `crack` | `crack_circumferential` | Nứt vòng một phần / kín chu vi | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `crack` | `crack_oblique_stepped` | Nứt xiên 30-60° / nứt bậc thang | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `crack` | `crack_branching_star` | Nứt chân chim / hình sao / chùm song song | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `crack` | `crack_wide_metal` | Nứt hở rộng thấy kim loại bên trong | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `crack` | `crack_weld_flange` | Nứt mối hàn dọc/vòng, chân mặt bích, lỗ bu-lông | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `crack` | `crack_leak_algae` | Nứt xuyên thành có rò khí / bị rong che một phần | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `corrosion` | `corr_speckle_pitting` | Rỉ điểm lấm tấm / rỗ sâu đơn & cụm | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `corrosion` | `corr_patch_scale` | Rỉ mảng nhỏ / >50% chu vi / vảy bong tróc | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `corrosion` | `corr_streak_blister` | Rỉ chảy vệt / rỉ dưới lớp sơn phồng rộp | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `corrosion` | `corr_weld_flange_galv` | Rỉ quanh mối hàn / mặt bích-bu lông / gần anode | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `corrosion` | `corr_mic_perf_thin` | Ăn mòn vi sinh đen xanh / thủng lỗ / mỏng thành có mép | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `wear` | `wear_abrasion_scratch` | Mòn sáng bóng do cáp-neo cọ / xước dài | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `wear` | `wear_gouge_dent` | Rãnh cắt / móp nhẹ / móp sâu | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `wear` | `wear_oval_buckle` | Bẹp ống oval / cong vênh / lõm kèm nứt | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `coating` | `coating_paint` | Bong sơn mảng nhỏ-lớn / phồng rộp sơn | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `coating` | `coating_concrete_spall` | Bong bê tông lộ lưới thép / nứt bê tông / mất đoạn bọc | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `hardware_joint` | `hw_flange_gasket` | Thiếu bu-lông / bu-lông rỉ / mặt bích lệch-hở / rò gioăng | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `hardware_joint` | `hw_clamp_saddle_anode` | Kẹp ống gãy / gối đỡ sụp / anode mòn 50%-hết-rơi mất | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `leak` | `leak_plumes_crust` | Rò bong bóng nhỏ / phun mạnh / dầu loang / cặn rò khô | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `biofouling` | `bio_barnacles_kelp` | Hà dày che khuyết tật / rong dài | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `biofouling` | `bio_mud_net_rope` | Bùn phủ nửa ống / lưới đánh cá quấn / dây thừng cọ | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `combined` | `combo_crack_rust_dent` | Nứt+rỉ / móp+nứt / rỉ+bong sơn | 5/5/5 = **15** | 17/17/16 = **50** | OK |
| `combined` | `combo_weld_leak_edge` | Nứt mối hàn+rò / mép vùng sáng đèn / cá che một phần | 5/5/5 = **15** | 17/17/16 = **50** | OK |

## Phân bố vị trí đồng hồ (`network`)

- `1h`: 53 mẫu
- `2h`: 39 mẫu
- `3h`: 45 mẫu
- `6h`: 48 mẫu
- `9h`: 34 mẫu
- `10h`: 39 mẫu
- `11h`: 40 mẫu
- `12h`: 62 mẫu

- **Số ô dưới ngưỡng:** `0`
