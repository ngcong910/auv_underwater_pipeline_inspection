# Khảo sát Hiện trạng Hệ thống & Giới hạn Động cơ Stonefish 1.6 (Giai đoạn 0 — Đợt 2)

Tài liệu này được lập hoàn toàn từ việc đọc mã nguồn thực tế, chạy biên dịch và chạy đo nền (`baseline`) thực nghiệm trên Windows 11 Native (`i5-12600K`, `RAM 48 GB`, `RTX 4070 SUPER`). **Không có bất kỳ số liệu hay tên hàm API nào được suy đoán.**

---

## 1. Sơ đồ kiến trúc lớp & luồng dữ liệu đa luồng

### 1.1. Sơ đồ lớp chính (`windows_native/mola_pipeline_win` & `Stonefish 1.6`)

```mermaid
classDiagram
    class GraphicalSimulationApp {
        +Init()
        +StartSimulation()
        +LoopInternal()
        +RenderLoop()
        +DoHUD()
        +ProcessInputs()
        +GetDrawingTime() double
    }
    class MolaApp {
        -opts_ : RunOptions
        -following_ : bool
        -brightSun_ : bool
        +StartSimulation()
        +ProcessInputs()
        +KeyDown(SDL_Event*)
        +KeyUp(SDL_Event*)
        +DoHUD()
        -CaptureMainViewportPng(path)
        -MaybeCaptureGpuSnapshots(MolaManager*)
    }
    class SimulationManager {
        +BuildScenario()*
        +SimulationStepCompleted(dt)*
        +StepSimulation(dt)
        +UpdateDrawingQueue()
        +AddAnimatedEntity(unique_ptr~AnimatedEntity~)
        +GetRobot(name) Robot*
        +GetOcean() Ocean*
        +GetAtmosphere() Atmosphere*
        +GetDynamicsWorld() btSoftMultiBodyDynamicsWorld*
        +EnableCollision(entA, entB)
        +AddContact(unique_ptr~Contact~)
    }
    class MolaManager {
        -vision_ : mola_cv::InspectionVision
        -alloc_ : Allocation
        -waypoints_ : vector~Waypoint~
        -capturePoses_ : vector~CapturePose~
        -thr_[8] : Thruster*
        -lights_[2] : Light*
        -servos_[2] : Servo*
        -beacons_[3] : Light*
        -dvl_ : DVL*
        -camera_ : ColorCamera*
        -segCam_ : SegmentationCamera*
        -depthCam_ : DepthCamera*
        -fls_ : FLS*
        +BuildScenario()
        +SimulationStepCompleted(dt)
        +SaveLatestCameraSnaps(...)
        +FinalizeReports()
    }
    class InspectionVision {
        +ProcessCameraFrame(...) PipeTrackResult
        +ProcessFlsFrame(...) FlsTrackResult
        +UpdateDefectMap(...)
        +ExportReports(...)
    }
    class FeatherstoneRobot {
        -dynamics_ : FeatherstoneEntity*
        +GetDynamics() FeatherstoneEntity*
        +GetBaseLink() SolidEntity*
    }
    class AnimatedEntity {
        -traj_ : unique_ptr~Trajectory~
        +Update(dt)
        +GetTrajectory() Trajectory*
    }
    GraphicalSimulationApp <|-- MolaApp
    SimulationManager <|-- MolaManager
    MolaApp o-- MolaManager : owns
    MolaManager *-- InspectionVision : owns
    MolaManager --> FeatherstoneRobot : robot_ (mola_auv)
    SimulationManager o-- AnimatedEntity : entities_[]
```

### 1.2. Luồng chạy đa luồng & biến dùng chung

Stonefish tách biệt rõ ràng **luồng vật lý** (`simulationThread` trong `GraphicalSimulationApp.cpp:989`) và **luồng chính SDL/OpenGL** (`LoopInternal()` + `RenderLoop()`):

```mermaid
flowchart LR
    subgraph MainGL["Luồng chính SDL / OpenGL (Render & GUI)"]
        EV["SDL_PollEvent -> KeyDown / KeyUp"] -->|"atomic write g_cmd"| PI["ProcessInputs(): đọc GetDrawingTime(), kiểm tra exitAfter / quit"]
        PI --> RL["RenderLoop(): OpenGLPipeline::Render()"]
        RL -->|"glMapBuffer PBO ready"| CB["Callback cảm biến thị giác:<br/>OnCameraFrame / OnSegFrame / OnDepthFrame / OnFlsFrame"]
        CB -->|"ProcessCameraFrame + UpdateDefectMap<br/>(khóa camMutex_)"| HUD["MolaApp::DoHUD()<br/>đọc atomics + glReadPixels chụp PNG"]
    end

    subgraph PhysThread["Luồng vật lý 100 Hz (SimulationThread -> Bullet 10 threads)"]
        ADV["AdvanceSimulation() -> stepSimulation(dt=0.01s)"] -->|"AnimatedEntity::Update(dt)"| ANM["Cập nhật Trajectory (catmull-rom/manual)"]
        ADV -->|"PostTickCallback"| STEP["MolaManager::SimulationStepCompleted(dt)"]
        STEP -->|"đọc camConf_/flsConf_/atomics<br/>chạy AutoPipelineControl + Allocation"| THR["Thruster::SetSetpoint() / Light::Switch()"]
        STEP -->|"UpdateDrawingQueue()<br/>(khóa drawingQueueMutex_)"| DQ["Double-buffered drawingQueueCopy_"]
    end

    DQ -.->|"SDL_LockMutex(drawingQueueMutex_)"| RL
    EV -.->|"std::atomic g_cmd.*"| STEP
    CB -.->|"std::atomic camConf_, flsConf_, camSeq_, segSeq_"| STEP
    STEP -.->|"std::atomic posX_, depth_, speed_, ... + stateMutex_"| HUD
    RL -.->|"MaybeCaptureGpuSnapshots -> camMutex_, segMutex_"| CB
```

**Các biến dùng chung giữa luồng (đã xác minh trong `main.cpp`):**
1. **`g_cmd` (`struct Command` toàn cục, dòng 54–69):** hoàn toàn dùng `std::atomic` (`surge`, `sway`, `heave`, `yaw`, `throttle`, `lightTilt`, `depthHold`, `stabilize`, `stop`, `lightsOn`, `lightsChanged`, `tiltChanged`, `showPip`, `pipChanged`, `showSegPip`, `autoMode`, `reqJerlov`, `reqSunElev`, `manualSnapReq`) truyền lệnh từ luồng SDL sang luồng vật lý.
2. **Đệm ảnh cảm biến (`main.cpp:1046–1065`):**
   - `camMutex_`: bảo vệ `lastCamRgb_`, `lastCamW_`, `lastCamH_`, `lastTrack_`, `lastRawDets_`, `vision_` giữa callback `OnCameraFrame` (luồng GL) và `SaveLatestCameraSnaps` / `FinalizeReports` (luồng GL GUI/thoát) hoặc `ConfirmedDefects()` (luồng vật lý!).
   - `segMutex_`: bảo vệ `lastSegRaw_`, `lastSegDisp_`, `segIdToClass_`, `segIdToName_`, `segMapBuilt_`.
   - `depthMutex_`: bảo vệ `lastDepthM_`, `lastDepthW_`, `lastDepthH_`.
   - `stateMutex_`: bảo vệ chuỗi trạng thái `autoState_` giữa luồng vật lý (`SetAutoState`) và luồng GL (`DoHUD` gọi `GetAutoState`).
   - Toàn bộ biến telemetry (`posX_`, `posY_`, `depth_`, `altitude_`, `heading_`, `rollDeg_`, `pitchDeg_`, `speed_`, `simTime_`, `pipeProgressM_`, `pipeZApprox_`, `lastFps_`, `camConf_`, `camCenterNorm_`, `camAngleRad_`, `flsConf_`, `flsBearing_`, `camSeq_`, `segSeq_`) dùng `std::atomic`.

### 1.3. Sai khác giữa phần tóm tắt §1.4 trong đề bài và mã nguồn thật

| Nội dung trong §1.4 | Thực tế kiểm tra trong mã nguồn (`main.cpp` / `.scn`) |
|---|---|
| Máy trạng thái gồm `SEARCH` | `main.cpp:845–962` (`AutoPipelineControl`) chỉ chuyển giữa `MANUAL`, `DIVE`, `TRACK_CAM`, `TRACK_FLS`, `TRACK_MAP`, `LOST`, `END_OF_PIPE`. Chữ `SEARCH` chỉ nằm trong comment dòng 6 đầu file, không có code chuyển vào trạng thái `SEARCH`. |
| Phím nóng môi trường & HUD | `main.cpp:1167–1174` dùng phím `1/2/3/4` chọn 4 mức Jerlov `0.15 / 0.45 / 0.75 / 0.90`, `5` bật/tắt mặt trời `50° / 2°`, `P` đổi PiP `Cam+Seg <-> Cam+FLS`, `N` chụp thủ công. |
| Số khuyết tật & bộ sinh `collect_dataset` | `vision_autonomy.h` hỗ trợ 3 lớp (`corrosion`, `crack`, `wear`); `dataset_collector.h` giải mã `pipe=1`, `crack=2`, `corrosion=3`, `wear=4`, `hardware=5`, `marine_life=6`, và xuất YOLO 2 lớp (`0=crack`, `1=corrosion`) trong `s1_s4_paired`. |

---

## 2. Cách cá và khuyết tật hiện tại đang được tạo

### 2.1. Cá hiện tại (`scenarios/inspection_fish.scn`, sinh bởi `tools/generate_assets.py:1825–1980`)
- Gồm đúng **50 thực thể `<animated>`**:
  - **40 cá bơi đàn** (3 loài mesh tự sinh: `fish_silver.obj`, `fish_striped.obj`, `fish_grouper.obj`), chia 5 đàn quanh tuyến ống (`PelagicA`, `ReefB`, `PelagicC`, `ReefD`, `GrouperE`).
  - **1 cá đuối Manta Ray** (`MantaRay_01`) + **1 cá mập rạn san hô** (`ReefShark_01`).
  - **8 cụm bọt khí** (`GasLeakBubbles_00..07`) trồi dọc theo cột rò khí tại khuyết tật `D05` bằng `<trajectory type="pwl" playback="repeat">`.
- **Cơ chế hoạt động:** toàn bộ dùng `collisions="false"`, `<physical><mesh filename="fish/mesh/proxy_box.obj" .../></physical>`, và `<trajectory type="catmull-rom" playback="repeat">` (hoặc `pwl`) với các `<keypoint>` cố định tuần hoàn. Do `collisions="false"`, `AnimatedEntity::BuildRigidBody(false)` gắn cờ `CF_NO_CONTACT_RESPONSE` và nạp vào nhóm `MASK_ANIMATED_NONCOLLIDING` — **cá bơi xuyên qua robot và đường ống, không có bất kỳ va chạm vật lý hay phản ứng né/bu quanh đèn nào**.

### 2.2. Khuyết tật hiện tại & file đáp án
- **Cảnh chính `pipeline_inspection.scn` (`inspection_pipeline.scn`):** 46 vật `<static>` gồm 11 đoạn ống 82 m (`PipeSeg_00..10`), mặt bích, anode và **16 khuyết tật** dạng decal cong (`pipe_defect_patch_*.obj`), dán nổi trên thân ống (`5 crack`, `6 corrosion`, `5 wear`). File đáp án nằm ở **`config/defects_ground_truth.yaml`** (`seed=42`, tọa độ NED + lý trình `s_m` + góc `theta_deg`).
- **Cảnh thu dataset (`dataset_trainval.scn`, `dataset_test.scn`, `dataset_test_hard.scn`):** dùng mesh 3D vết nứt ăn âm (`0.5–1.25 mm`) và mảng gỉ 3D hữu cơ để `SegmentationCamera` tự tạo mask chính xác từng pixel; đáp án nằm tại **`config/dataset_trainval_ground_truth.yaml`** (`seed=101`, 18 lỗi) và **`config/dataset_test_ground_truth.yaml`** (`seed=202`, 12 lỗi).
- Tuyến tham chiếu cho `TRACK_MAP` nằm tại **`config/pipeline_waypoints.csv`** (83 điểm cách đều 1 m dọc ống 82 m).

---

## 3. Giới hạn thật của thư viện Stonefish 1.6 ảnh hưởng trực tiếp tới Đợt 2

*(Xác minh trực tiếp từ mã nguồn C++ trong `E:\stonefish_win\src\Library\`, không đoán hàm.)*

1. **Hạt bụi lơ lửng (`Ocean.h`, `OpenGLOcean.h`, `OpenGLOceanParticles.cpp`):**
   - `sf::Ocean` chỉ công khai `void SetParticles(bool enabled)` và `void SetWaterType(Scalar type)` (`0..1`).
   - **`OpenGLOcean::SetWaterType(GLfloat t)` (`OpenGLOcean.cpp:338–350`) bị lỗi truy cập ngoài biên nếu `t >= 1.0`:** nó tính `id = (int)truncf(t * 63.f)` rồi đọc `absorption_[id+1]` trên mảng 64 phần tử! Vì vậy app **luôn phải kẹp `jerlov <= 0.99`**.
   - Số lượng hạt (`numOfParticles`) và tầm nhìn hạt (`visibleRange`) trong `OpenGLOceanParticles` được cấp phát cố định nội bộ khi khởi tạo trong `OpenGLOcean`, **không có hàm công khai nào để đổi mật độ hay kích thước hạt lúc chạy**. Vì nguyên tắc không sửa mã Stonefish, Giai đoạn 3 phải kết hợp `SetParticles(true)` + nội suy `SetWaterType(jerlov)` theo vùng/bùn + lớp hậu xử lý xấp xỉ trên buffer `ColorCamera` (nêu rõ trong tài liệu là xấp xỉ).
2. **Đèn Spotlight (`actuators/Light.h`):**
   - `sf::Light` chỉ có `void Switch(bool on)` sau khi khởi tạo; **không có setter chỉnh độ rọi `illuminance` hay góc mở `cone_angle` lúc chạy**. Để có phím đổi 3 mức sáng ở Giai đoạn 3 mà không sửa Stonefish, cần đặt nhiều cấp `<light>` đồng tâm trong `.scn` (hoặc bật tổ hợp đèn yếu/mạnh + điều chỉnh `SetExposureCompensation`).
3. **Vật `<animated>` và va chạm với robot (`AnimatedEntity.cpp`, `SimulationManager.cpp`, `FeatherstoneRobot.h`):**
   - `AnimatedEntity` hỗ trợ quỹ đạo tự lái mỗi bước via `<trajectory type="manual">` → **`sf::ManualTrajectory`** (`SetTransform(const Transform&)`, `SetLinearVelocity(const Vector3&)`, `SetAngularVelocity(const Vector3&)`). Cần chú ý `AnimatedEntity::Update(dt)` chạy ở **PostTickCallback** (`SimulationManager.cpp:1667`), **sau khi Bullet đã giải va chạm** nhưng **trước `SimulationStepCompleted(dt)`** (`SimulationManager.cpp:1718`).
   - `MolaManager` khởi tạo `SimulationManager(..., CollisionFilter::EXCLUSIVE)` — trong chế độ `EXCLUSIVE`, va chạm xảy ra trừ khi gọi `DisableCollision`, NHƯNG nếu cá là `AnimatedEntity`:
     - Trong `SimulationManager::CustomMaterialCombinerCallback` (`SimulationManager.cpp:1275–1312`), **mọi cặp chứa `EntityType::ANIMATED` đều bị gán `friction = 0`, `restitution = 0` và bỏ qua vận tốc tiếp xúc**.
     - `AnimatedEntity` tạo `btRigidBody` khối lượng `0` (`CF_KINEMATIC_OBJECT`), nên ngay cả với `collisions="true"` (`MASK_ANIMATED_COLLIDING`), phản ứng va chạm trong Bullet chỉ là tách lún đơn thuần, **không mô phỏng đúng tỉ số khối lượng** (cá cơm `0.04 kg` cũng đẩy nặng ngang cá mú `15 kg`!).
     - Hơn nữa, MOLA AUV là `FeatherstoneRobot` (đa vật thể `btMultiBody`), và `SimulationStepCompleted()` chạy ở cuối tick nên lực `AddLinkForce()` có thể bị xóa ở đầu tick kế tiếp trước khi tích phân nếu không thận trọng; trong khi **`FeatherstoneRobot::GetDynamics()->GetMultiBody()`** (`btMultiBody`) cùng `SolidEntity::GetAugmentedMass()` / `GetAugmentedInertia()` cho phép áp thẳng **xung vận tốc bảo toàn động lượng** ($\Delta \mathbf{v}, \Delta \boldsymbol{\omega}$) cực kỳ chính xác ngay lúc va chạm giữa capsule cá và OBB robot!
4. **Hiệu năng 300–1000+ decal cho `SegmentationCamera`:**
   - `OpenGLSegmentationCamera.cpp:275` gán `segId = uint16_t(r.objectId + 1)` cho mỗi `Entity` (tối đa `65,533` entity). Tuy nhiên hàng trăm mesh decal và vật liệu look riêng có thể làm tăng draw call mạnh; giải pháp tối ưu ở Giai đoạn 2 là nướng (bake) khuyết tật vào atlas texture theo từng đoạn ống kết hợp proxy patch cực nhẹ (`8–12` tam giác) cho `SegmentationCamera` giữ ID riêng từng khuyết tật.
5. **Bẫy đường dẫn và CSDL địa hình trên Windows:**
   - `GetFullPath()` của Stonefish chỉ coi đường dẫn bắt đầu bằng `/` là tuyệt đối (`main.cpp` truyền `..` thay cho `$(find mola_auv_sim)`). Heightmap 16-bit cần `np.flipud` khớp `stbi_set_flip_vertically_on_load(true)`.
6. **Thư viện AI trên máy tại thời điểm khảo sát:**
   - **RTX 4070 SUPER (12 GB VRAM, driver 621.01)** có sẵn.
   - Python 3.10 hiện có `torch 2.14.1` **bản CPU** (`torch.cuda.is_available() == False`), `onnx-weekly 1.24`, `onnxruntime 1.23.2` (CPU), `opencv-contrib-python 5.1.0`, `scipy`, `scikit-learn`, `jsonschema`, `PyYAML`, `imageio-ffmpeg` (`ffmpeg-win-x86_64-v7.1.exe`). `ultralytics` chưa cài, nhưng `msys2 ucrt64` có gói **`mingw-w64-ucrt-x86_64-onnxruntime 1.29.0-2`** sẵn sàng cài qua `pacman` để app C++ liên kết trực tiếp ONNX Runtime!

---

## 4. Số đo nền (Baseline) Giai đoạn 0 (`--auto --exit-after 120`, chất lượng `high`)

- **Lệnh đã chạy:**
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\admin\OneDrive\Documents\Desktop\project1\windows_native\run_mola_win.ps1" `
    -Scene inspection -Quality high --auto --exit-after 120 `
    --report-dir auv_underwater_pipeline_inspection/reports/baseline_stage0 `
    --snap-dir auv_underwater_pipeline_inspection/docs/screenshots `
    --snap-prefix stage0_base --snap-at 15,60,115
  ```
- **Thời gian nạp cảnh & giải IC:** `7.76 giây` tới `Ready for running...` (`8.81 giây` wall-clock tới dòng telemetry đầu tiên sau 1 s ẩn console). Tổng thời gian chạy 120 s mô phỏng: `128.98 giây` wall-clock.
- **FPS đo thực tế (`1600×900`, `high`):** trung bình **`218.9 FPS`** (`min = 179`, `max = 231` trên 59 mẫu telemetry).
- **Hành trình tự hành (120 s ở tốc độ mặc định `0.42 m/s`):**
  - Chuyển sang **`TRACK_CAM`** gần như tức thì (`59/60` log ở `TRACK_CAM`, `1/60` khởi đầu `TRACK_MAP`).
  - Khảo sát được **`37.0 / 82.0 m` (`45.1%`)** tuyến ống (với 7 khuyết tật ground truth `D01..D07` nằm trong đoạn `s ≤ 37.5 m`).
- **Kết quả đánh giá phát hiện khuyết tật (`tools/evaluate_inspection.py --threshold 0.85`):**
  - Xuất `11` khuyết tật xác nhận -> khớp **100% (7/7)** khuyết tật nằm trong đoạn đã đi (`D01..D07`, sai số 3D cục bộ `0.006 – 0.065 m` trừ `D03=0.325 m` và `D06=0.514 m`).
  - So với toàn bộ `16` khuyết tật của tuyến 82 m: `TP(cùng lớp) = 6`, `FP = 5`, `FN = 10` (`Precision = 54.5%`, `Recall = 37.5%`, `F1 = 44.4%`, sai số 3D TB = `0.080 m`; chỉ tính định vị không phân lớp: `TP = 7/16`, `Precision = 63.6%`, `Recall = 43.8%`, `MeanErr = 0.142 m`).
- **Ảnh chụp kiểm chứng baseline:**
  - `docs/screenshots/stage0_base_01_t15_{view,cam,cv,seg}.png`
  - `docs/screenshots/stage0_base_02_t60_{view,cam,cv,seg}.png`
  - `docs/screenshots/stage0_base_03_t115_{view,cam,cv,seg}.png`

---

## 5. Kế hoạch chi tiết các giai đoạn tiếp theo (Đợt 2)

1. **Giai đoạn 1 (`pipeline_network.scn`):** Viết `tools/gen_pipeline_network.py --seed N` sinh mạng ống **≥ 260 m** (ống chính D=0.5 m ≥ 120 m nhiều khúc cua, nhánh T và nhánh Y D=0.3 m, đoạn song song 1.2 m, chỗ bắt chéo 2 tầng, mặt bích, mối hàn, kẹp ống, gối đỡ, anode, van/manifold, vỡ bọc bê tông, vùi cát, free-span, lưới/dây thừng, mỏ neo, địa hình ±1.5 m), xuất `network_ground_truth.json` + `network_waypoints.csv`, cập nhật `run_mola_win.ps1 -Scene network`, kiểm chứng FPS ≥ 45.
2. **Giai đoạn 2 & 2B (`tools/gen_defects.py`):** Sinh **≥ 360 khuyết tật + ≥ 110 mẫu nhiễu** phân bố cụm không đều quanh chu vi cho `network` và **≥ 1,200 khuyết tật** cho `defect_gallery.scn` — phủ kín **toàn bộ 8 nhóm / mọi dòng Bảng 2B × 3 mức độ × ≥ 40 biến thể texture ≥ 1024 px** (normal map + alpha). Nướng texture theo đoạn ống + giữ proxy ID riêng cho `SegmentationCamera`, đo FPS trước/sau, xuất `network_defects_ground_truth.json` và `reports/thong_ke_khuyet_tat.md`.
3. **Giai đoạn 3 (Bụi, bùn & tầm nhìn kém):** Tạo `config/turbidity_zones.json` (có vùng bão bùn < 1 m), thêm ≥ 3 dòng rò `<current type="jet">`, thêm đèn thứ 3 chiếu xiên mạn giảm tán xạ ngược + phím đổi 3 mức sáng + phím `1/2/3/4` đổi môi trường, mô phỏng đám mây bùn bốc lên 10–20 s khi `alt < 0.6 m` / thruster thổi đáy (tăng Jerlov cục bộ + hậu xử lý camera có chú thích xấp xỉ), chụp ma trận 8 ảnh đo tầm nhìn cực đại.
4. **Giai đoạn 4 (`fish_school.h` — ≥ 260 cá, 5 loài, va chạm vật lý thật):** Sinh mesh/texture LOD cho 5 loài (cá nhỏ bơi đàn, cá vừa theo nhóm, cá lớn 15 kg, cá đáy, sứa), chạy Boids spatial-hash `< 1 ms/step` qua `ManualTrajectory`, bu đèn gây che camera, chui thruster gây mất 50% lực đẩy 3 s, tiêm xung va chạm bảo toàn động lượng lên `btMultiBody`, chạy `--test-fish-collision` kiểm chứng độ lệch và hồi phục, xuất `reports/collisions_*.csv`, giữ FPS ≥ 40.
5. **Giai đoạn 5C (≥ 20.000 ảnh mô phỏng & JSON Schema chuẩn):** Thu bộ `datasets/pipeline_v2/` đa seed tách biệt `train/val/test` (≥ 10% ảnh âm không ống, lọc trùng pHash), tự động xuất cả COCO JSON và JSON từng ảnh đúng lược đồ mục 5C.4, kiểm lỗi 0 error bằng `tools/validate_labels.py`, xuất 200 ảnh `preview/` và công cụ `tools/label_review.py` (LabelMe/CVAT).
6. **Giai đoạn 5.1 & 5B (AI ONNX trong C++ & Bộ nhập dataset):** Cài `onnxruntime` C++ (`pacman`) và PyTorch CUDA nếu cần để huấn luyện trên RTX 4070 SUPER mô hình phân đoạn ống (báo Test IoU) + mô hình phát hiện khuyết tật từ đầu (`ai/`), xuất ONNX chạy đa luồng trong C++ (`--detector classic|ai|both`). Xây dựng `tools/import_dataset.py` (6 định dạng), `--import-defects`, `--import-route`, `--replay-images`; **không tự tải dataset mạng khi chưa xin phép**, chỉ lập danh sách `docs/NGUON_DU_LIEU.md` chờ người dùng duyệt và thử nghiệm 4 cấu hình sim→target trên gói kiểm thử tổng hợp cục bộ.
7. **Giai đoạn 5.2, 6 & Tổng quan tài liệu:** Viết EKF (`DVL+IMU+Pressure`), VFH tránh cá/vật cản, bộ lập lịch phủ đồ thị người đưa thư Trung Hoa qua ngã T/Y (`≥ 90%` mạng ống), tái phân bổ 7 thruster khi kẹt và RTH pin 20%. Hoàn thiện HUD mini-map, báo cáo HTML (`reports/khao_sat_*.html`), quay video, replay log, xác minh toàn bộ tài liệu khoa học + ≥ 15 bài báo 2020–2026 qua tìm kiếm web thật (`docs/TONG_QUAN_TAI_LIEU.md`), rà soát lại tất cả tiêu chí Mục 7 trước khi kết thúc.
