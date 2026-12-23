# Mô phỏng

Phần này chỉ mô phỏng vật lý, thế giới, quang học và cảm biến. Không có bộ điều khiển nào ở đây.

| Thư mục | Nội dung |
|---|---|
| `stonefish/` | Thư viện Stonefish 1.6, giữ nguyên |
| `vehicles/auv_white/` | Robot trắng: `vehicle.yaml` là nguồn số liệu duy nhất; mesh, file `.scn` và ma trận phân bổ lực đều sinh ra từ đó |
| `scenarios/` | `development.scn` (30 m) và `pipeline_1000m.scn` (1 km) |
| `assets/pipelines/` | Ống, đáy biển, khuyết tật do công cụ sinh ra (không đưa lên git) |
| `environment/` | Cấu hình độc lập: nước, ánh sáng, dòng chảy, vùng thả, bộ cảm biến |
| `scripts/` | Công cụ dòng lệnh; `scripts/sim_tool/` là chương trình C++ để đo động lực học và chụp ảnh cặp |
| `dataset/` | Cấu trúc dataset (ảnh không đưa lên git) |

## Chuẩn bị

```bash
bash ros2_ws/build.sh                                                   # Stonefish + ROS 2
cmake -S simulation/scripts/sim_tool -B simulation/scripts/sim_tool/build -DCMAKE_BUILD_TYPE=Release
cmake --build simulation/scripts/sim_tool/build -j4                      # công cụ C++
python3 simulation/scripts/generate_pipeline.py --preset development     # ống 30 m
python3 simulation/scripts/generate_pipeline.py --preset pipeline_1000m  # ống 1 km
```

## Ghép một cảnh theo ý muốn

```bash
python3 simulation/scripts/compose_scenario.py --scenario development \
    --water turbid --lighting low_ambient --current cross_flow \
    --deployment offset_near_surface --sensors development_preview \
    --out simulation/scenarios/generated/thu_nghiem.scn
```

Mỗi nhóm cấu hình là một file YAML riêng trong `environment/`, đổi cái này không ảnh hưởng cái kia.
