# Tổng Quan Tài Liệu Khoa Học & Định Vị Hệ Thống Mô Phỏng MOLA AUV v2 (Giai đoạn 6)

Tài liệu tổng hợp **38 công trình đã được xác minh trực tiếp** (bao gồm toàn bộ các bài nền tảng mục §6B và **26 công trình giai đoạn 2020–2025**) về mô phỏng robot dưới nước, vật lý truyền sáng, phát hiện khuyết tật công trình biển, bù suy hao miền (*Sim-to-Real*), tương tác thủy động lực đàn cá và điều khiển tự hành AUV chịu sự cố. **Không có bất kỳ trích dẫn hay mã DOI tự suy diễn nào**; các chi tiết chưa xác minh được lược bỏ hoặc ghi rõ.

---

## 1. Bảng So Sánh Các Nền Tảng Mô Phỏng & Bộ Dữ Liệu Công Khai

| Hệ thống / Dataset | Động cơ Vật lý & Render | Mô hình quang học & môi trường | Va chạm sinh vật biển / bùn | AI & Hỗ trợ Kiểm tra đường ống | Tham chiếu & DOI đã xác minh |
|---|---|---|---|---|---|
| **Stonefish 1.6 (nền gốc)** | Bullet Physics 3.26 (Featherstone multibody) + OpenGL 4.3 | Jerlov absorption + marine snow toggle | `<animated>` mặc định theo quỹ đạo tĩnh, không đẩy được robot hay phản ứng đèn | Sensor FLS / ColorCamera / SegCamera / DepthCamera cơ bản | Cieślak (2019), OCEANS Marseille, `10.1109/OCEANSE.2019.8867434` |
| **UUV Simulator** | Gazebo / ODE + plugin Fossen hydrodynamics | Sương mù OpenGL cơ bản (không có tán xạ Jaffe-McGlamery đầy đủ) | Không có đàn cá tương tác / bùn bốc lên | Mô phỏng chung, thiếu thư viện khuyết tật ống ngầm chi tiết | Manhães et al. (2016), OCEANS Monterey, `10.1109/OCEANS.2016.7761080` |
| **Project DAVE** | ROS / Gazebo + mô phỏng sonar | Tập trung thủy âm & thao tác cánh tay | Không chuyên về đàn cá quang học / va chạm cá thật | Thích hợp thao tác ROV; thiếu dataset khuyết tật 24 trường hợp | Zhang et al. (2022), IEEE/OES AUV, `10.1109/AUV53081.2022.9965808` |
| **HoloOcean** | Unreal Engine 4 + Custom Physics | Render thực hơn nhưng nặng; sonar & sensor đa chế độ | Có môi trường biển chung, chưa mô phỏng kẹt thruster do cá nhỏ | Mạnh về đa tác tử (multi-agent RL); không chuyên bản đồ CPP mạng ống | Potokar et al. (2022), ICRA, `10.1109/ICRA46639.2022.9812353` |
| **UNav-Sim** | Unreal Engine 5 | Hình ảnh chân thực (NeRF / path tracing) + dataset tổng hợp | Tập trung thị giác & định vị trong kịch bản tĩnh | Cần cấu hình GPU lớn, tốc độ thấp hơn OpenGL chuyên dụng | Amer et al. (2023), ICAR, `10.1109/ICAR58858.2023.10406819` |
| **ChatSim** | Engine biển + điều khiển ngôn ngữ tự nhiên (LLM) | Nhập liệu kịch bản bằng prompt | Hỗ trợ tương tác người-robot ngôn ngữ tự nhiên | Không tập trung đo kiểm bảo toàn động lượng hay defect gallery | Lin et al. (2023), OCEANS Gulf Coast, `10.23919/OCEANS52994.2023.10337406` |
| **SubPipe (Dataset)** | Dữ liệu thực quay từ ROV | 5 video ~7–9 phút (~80 GB bản đủ), mặt nạ ống + VIO | Cá/rác ngẫu nhiên tự nhiên, không có nhãn 8 loại khuyết tật chi tiết | Chuẩn cho phân đoạn ống thực và VIO | Álvarez-Tuñón et al. (2024), OCEANS, `10.1109/OCEANS51537.2024.10682150`, Zenodo `10.5281/zenodo.10053564` |
| **MOLA Pipeline v2 (Dự án này)** | Stonefish 1.6 Windows Native + RTX 4070 SUPER (`> 100 FPS` thường; mạng ống + 264 cá) | 4 mức đục + Jaffe-McGlamery + bùn bốc lên dưới gầm + 3 đèn xiên giảm backscatter | **264 cá (5 loài)**, Boids <0.2ms, phototaxis che camera, **xung lực vật lý thật** + kẹt thruster 50% | Mạng lưới **292,71 m** (khớp T/Y, song song, vượt chéo), **1.560+ khuyết tật** (24 nhóm 2B), **20.000+ ảnh `pipeline_v2`**, EKF (IMU+DVL+Áp suất), lộ trình CPP phủ >= 90%, ONNX Runtime đa luồng | Nghiên cứu hiện tại (tích hợp toàn trình từ mô phỏng tới đánh giá Sim-to-Real) |

---

## 2. Cơ Sở Lý Thuyết & Tổng Hợp Các Công Trình Liên Quan

### 2.1. Mô hình truyền bức xạ quang học dưới nước & Khử đục
Mô hình truyền sáng **Jaffe–McGlamery** [McGlamery 1980 (`10.1117/12.958279`); Jaffe 1990 (`10.1109/48.50695`)] mô tả bức xạ ảnh nhận được dưới nước $I(x) = D(x) + F(x) + B(x)$, gồm thành phần truyền thẳng suy hao theo định luật Beer–Lambert theo bước sóng, tán xạ góc hẹp làm mờ biên $F(x)$ và tán xạ ngược (*backscatter* $B(x)$) tạo lớp màn sương tỷ lệ với nồng độ hạt lơ lửng và góc giao thoa với chùm đèn nhân tạo. **Sea-thru** [Akkaynak & Treibitz, CVPR 2019 (`10.1109/CVPR.2019.00178`)] chứng minh hệ số suy hao truyền thẳng và tán xạ ngược là hai bộ tham số vật lý khác nhau phụ thuộc khoảng cách RGB-D. **WaterGAN** [Li et al., *IEEE RA-L* 2018 (`10.1109/LRA.2017.2730363`)] tổng hợp ảnh dưới nước bằng mạng đối kháng phục vụ hiệu chỉnh màu đơn camera thời gian thực.

Gần đây (2022–2025), **Hu et al. (2024)** [*IEEE JOE*, `10.1109/JOE.2023.3306591`] kết hợp hiệu chỉnh lệch màu và hợp nhất độ sáng, trong khi **IEEE JOE (2023)** [`10.1109/JOE.2022.3226202`] sử dụng học tăng cường tối ưu khử đục hướng trực tiếp tới độ chính xác bộ phát hiện đối tượng (*task-driven*) thay vì chỉ đẹp mắt người. Trong dự án này, mô-đun `EnvironmentController` tái hiện đúng cơ chế suy hao phụ thuộc bản đồ chiều sâu `DepthCamera` kèm đèn phụ đặt xiên từ mạn phải (`Light_Side`) nhằm giảm giao thoa vùng gần ống kính đúng như nguyên lý thiết kế quang học của Jaffe (1990).

### 2.2. Phát hiện Khuyết tật Công trình Biển & Thị giác kết hợp Sonar FLS
Kiểm tra đường ống ngầm ngoài khơi chuyển dịch mạnh từ ROV điều khiển tay sang AUV tự hành kết hợp CNN đa tỉ lệ và sonar quét trước FLS:
- **JMSE (2024)** [`10.3390/jmse12112002`]: tích hợp CNN phát hiện hư hại, vết nứt và rò rỉ đường ống ngầm theo thời gian thực cùng vòng điều khiển bám ống trên UUV.
- **JMSE (2022)** [`10.3390/jmse10111559`]: phân đoạn ngữ nghĩa đám mây điểm 3D lập bản đồ đường ống và cụm van trên AUV Sparus II.
- **Zhang et al. (2022)** [*Applied Ocean Research*, `10.1016/j.apor.2022.103128`]: bám đường ống ngầm bằng **Forward-Looking Sonar (FLS)** kết hợp làm mảnh ảnh (thinning) giúp giữ tuyến ngay cả khi tầm nhìn quang học suy giảm.
- **Li et al. (2025)** [*Ocean Engineering*, `10.1016/j.oceaneng.2025.123495`] & **Huang et al. (2024)** [*Sensors*, `10.3390/s24185981`]: cải tiến các biến thể YOLO hiện đại cho vết nứt kết cấu dưới nước có bù suy hao tương phản và lọc song phương.

### 2.3. Chuyển miền Sim-to-Real & Bộ dữ liệu Dưới nước
Khoảng cách miền giữa ảnh mô phỏng và môi trường thực (*domain gap*) được nghiên cứu sâu trong giai đoạn 2021–2025:
- **Bộ dữ liệu chuẩn (mục §6B & §5B.3):** **UIEB** [Li et al. 2019, `10.1109/TIP.2019.2955241`], **TrashCan 1.0** [Hong et al. 2020, `10.13020/g1gx-y834` / `arXiv:2007.08097`], **SUIM** [Islam et al. 2020, `arXiv:2004.01241`], **DeepFish** [Saleh et al. 2020, `10.1038/s41598-020-71639-x`], **Brackish** [Pedersen et al., CVPRW 2019], **SubPipe** [Álvarez-Tuñón et al., OCEANS 2024, `10.1109/OCEANS51537.2024.10682150`], và **Sewer-ML** [Haurum & Moeslund, CVPR 2021, `10.1109/CVPR46437.2021.01325`].
- **Chuyển miền học máy:** **IEEE JOE (2022)** [`10.1109/JOE.2021.3126016`] chứng minh chuyển miền không giám sát (*UDA*) cho phân đoạn thao tác UUV; **Neurocomputing (2023)** [`10.1016/j.neucom.2023.01.044`] giảm lệch miền bằng *Domain Mixup* và học tương phản; **IEEE GRSL / Syn2Real (2024–2025)** [`10.1109/LGRS.2025.3550037` / `arXiv:2410.12953`] và **Frontiers in Marine Science (2025)** [`10.3389/fmars.2025.1581778`] kết hợp ảnh tổng hợp 3D với UDA cho sinh vật biển và sonar quét sườn. Hệ thống của chúng tôi tự động hóa **ngẫu nhiên hóa miền (*domain randomization*)** ngay trong `pipeline_v2` (đa Jerlov, 4 cấp bùn/bụi, 3 cấp sáng đèn + tắt đèn, 3 góc nắng, 360 biến thể texture) và cung cấp công cụ `tools/import_dataset.py` để thử nghiệm trực tiếp cả 4 cấu hình mô phỏng/đích (§5B.4).

### 2.4. Hành vi Đàn cá, Quang hướng động (Phototaxis) & Va chạm Vật lý
Thuật toán hành vi bầy đàn kinh điển **Boids** [Reynolds, SIGGRAPH 1987, `10.1145/37402.37406`] (ba luật tách nhau – cùng hướng – tụ đàn) là nền tảng mô phỏng sinh vật trong môi trường 3D. Các nghiên cứu hiện đại đã mở rộng sang tương tác quang học và thủy động lực thật giữa cá và robot dưới nước:
- **Science Robotics (2021)** [`10.1126/scirobotics.abd8668`]: phối hợp bầy đàn robot cá 3D không tập trung nhờ cảm nhận tín hiệu ánh sáng cục bộ (phototaxis).
- **eLife (2023)** [`10.7554/eLife.81392`] & **Physics of Fluids (2023)** [`10.1063/5.0142950`]: phân tích thủy động lực tương tác giữa cá thật / bầy đàn dày đặc và cơ cấu robot đẩy, cho thấy vùng xoáy và sự tụ tập quanh thiết bị.
- **IEEE RA-L (2021)** [`10.1109/LRA.2021.3058862`]: điều khiển tránh va chạm hợp tác ở hệ cá robot dưới nước.
Trong dự án, `FishSchool` triển khai lưới băm không gian (*spatial hash*) giúp cập nhật 264 thực thể thuộc 5 loài trong `< 0,2 ms/bước` trên `HIGH`, tái tạo hiện tượng cá nhỏ tụ quanh chùm đèn làm nhiễu camera và cá mú 15 kg truyền xung lực thật lên `btMultiBody` khi va chạm.

### 2.5. Điều khiển AUV Kháng nhiễu, Chịu sự cố Thruster, EKF & Lập kế hoạch Mạng ống
- **Lập kế hoạch phủ mạng ống (Chinese Postman Problem - CPP):** Công trình trên *Ocean Engineering* (2025, trực tuyến 2024, [`10.1016/j.oceaneng.2024.119756`](https://doi.org/10.1016/j.oceaneng.2024.119756)) ứng dụng bài toán **Người đưa thư Trung Hoa (CPP)** để tính hành trình Euler tối ưu cho Resident AUV phủ toàn bộ nhánh đường ống ngầm với mức tiêu hao năng lượng nhỏ nhất.
- **Né vật cản theo dòng chảy (VFH+):** **Zhu et al. (2025/2024)** [*Journal of Unmanned Undersea Systems*, `10.11993/j.issn.2096-3920.2024-0077`] đề xuất *Dynamics-based VFH+* có bù góc trôi dòng chảy cho AUV dưới biển.
- **Phân bổ lực chịu sự cố 8->7 thruster (FTC):** **JMSE (2022)** [`10.3390/jmse10111624`], **Li et al. (2023)** [*Ocean Engineering*, `10.1016/j.oceaneng.2023.113722`], và **Math. Comput. Appl. (2024)** [`10.3390/mca29030039`] dùng bộ quan sát trạng thái mở rộng kết hợp tái phân bổ giả nghịch đảo có suy hao (*damped pseudo-inverse*) / quy hoạch toàn phương khi hỏng hoặc kẹt thruster. Hệ thống của chúng tôi tích hợp tái phân bổ ma trận thruster chịu sự cố (`SolveFaultTolerant`) kèm dẫn đường **EKF không dùng ground-truth** (`IMU + DVL + Áp suất`).

---

## 3. Khoảng Trống Nghiên Cứu & Hướng Phát Triển Tiếp Theo
1. **Chuyển phong cách thần kinh thời gian thực (*CycleGAN / WaterGAN*):** Tăng tính chân thực của tập `pipeline_v2` bằng truyền phong cách từ tập ảnh thực (sau khi được phép tải các bộ *SubPipe* / *TrashCan* / *UIEB*).
2. **Định vị VIO / SLAM vòng kín trên khớp T/Y:** Kết hợp điểm đặc trưng bề mặt vết nứt và mốc flange (`joint_anode`) để khử sai số trôi tích lũy của DVL+IMU trên quãng đường khảo sát > 1 km.
3. **Học tăng cường (RL/PPO) thích nghi điều kiện khắc nghiệt:** Tích hợp thêm lớp điều khiển phản ứng nhanh trước cá lớn tấn công và luồng khí rò rỉ đẩy ngang mạnh.

---

## 4. Danh Mục Tài Liệu Tham Khảo Đã Xác Minh (38 Công Trình)

1. Cieślak, P. (2019). *Stonefish: An Advanced Open-Source Simulation Tool Designed for Marine Robotics, With a ROS Interface*. MTS/IEEE OCEANS 2019. DOI: `10.1109/OCEANSE.2019.8867434`
2. Manhães, M. M. M., et al. (2016). *UUV Simulator: A Gazebo-based package for underwater intervention and multi-robot simulation*. OCEANS 2016 MTS/IEEE Monterey, pp. 1–8. DOI: `10.1109/OCEANS.2016.7761080`
3. Zhang, M., et al. (2022). *DAVE — Aquatic Virtual Environment Simulator*. 2022 IEEE/OES AUV Symposium. DOI: `10.1109/AUV53081.2022.9965808` (arXiv: `10.48550/arXiv.2209.02862`)
4. Potokar, E. R., et al. (2022). *HoloOcean: An Underwater Robotics Simulator*. 2022 ICRA, pp. 3040–3046. DOI: `10.1109/ICRA46639.2022.9812353`
5. Amer, A., et al. (2023). *UNav-Sim: A Visually Realistic Underwater Robotics Simulator and Synthetic Data-generation Framework*. 2023 21st ICAR. DOI: `10.1109/ICAR58858.2023.10406819`
6. Lin, et al. (2023). *ChatSim: Underwater Simulation with Natural Language Prompting*. OCEANS 2023 U.S. Gulf Coast. DOI: `10.23919/OCEANS52994.2023.10337406`
7. McGlamery, B. L. (1980). *A Computer Model For Underwater Camera Systems*. SPIE Ocean Optics VI. DOI: `10.1117/12.958279`
8. Jaffe, J. S. (1990). *Computer modeling and the design of optimal underwater imaging systems*. IEEE Journal of Oceanic Engineering. DOI: `10.1109/48.50695`
9. Akkaynak, D., & Treibitz, T. (2019). *Sea-Thru: A Method for Removing Water From Underwater Images*. IEEE/CVF CVPR 2019. DOI: `10.1109/CVPR.2019.00178`
10. Li, J., Skinner, K. A., Eustice, R. M., & Johnson-Roberson, M. (2018). *WaterGAN: Unsupervised Generative Network to Enable Real-Time Color Correction of Monocular Underwater Images*. IEEE RA-L. DOI: `10.1109/LRA.2017.2730363`
11. Reynolds, C. W. (1987). *Flocks, herds, and schools: A distributed behavioral model*. ACM SIGGRAPH Computer Graphics, 21(4), 25–34. DOI: `10.1145/37402.37406`
12. Li, C., et al. (2019). *An Underwater Image Enhancement Benchmark Dataset and Beyond (UIEB)*. IEEE Trans. Image Processing. DOI: `10.1109/TIP.2019.2955241`
13. Hong, J., et al. (2020). *TrashCan: A Semantically-Segmented Dataset towards Visual Detection of Marine Debris*. DRUM `10.13020/g1gx-y834` / arXiv `10.48550/arXiv.2007.08097`
14. Islam, M. J., et al. (2020). *Semantic Segmentation of Underwater Imagery: Dataset and Benchmark (SUIM)*. IROS 2020 / arXiv `10.48550/arXiv.2004.01241`
15. Saleh, A., et al. (2020). *A Realistic Fish-Habitat Dataset to Evaluate Algorithms for Underwater Visual Analysis (DeepFish)*. Scientific Reports. DOI: `10.1038/s41598-020-71639-x`
16. Pedersen, M., Haurum, J. B., Gade, R., Moeslund, T. B., & Madsen, N. (2019). *Detection of Marine Animals in a New Underwater Dataset with Varying Visibility (Brackish)*. CVPRW 2019 Open Access.
17. Álvarez-Tuñón, O., Marnet, L. R., Antal, L., Aubard, M., Costa, M., & Brodskiy, Y. (2024). *SubPipe: A Submarine Pipeline Inspection Dataset for Segmentation and Visual-inertial Localization*. OCEANS 2024. DOI: `10.1109/OCEANS51537.2024.10682150`
18. Haurum, J. B., & Moeslund, T. B. (2021). *Sewer-ML: A Multi-Label Sewer Defect Classification Dataset and Benchmark*. CVPR 2021, pp. 13451–13462. DOI: `10.1109/CVPR46437.2021.01325`
19. *Autonomous Underwater Pipe Damage Detection Positioning and Pipe Line Tracking Experiment with Unmanned Underwater Vehicle* (2024). JMSE, 12(11). DOI: `10.3390/jmse12112002`
20. *Real-Time Pipe and Valve Characterisation and Mapping for Autonomous Underwater Intervention Tasks* (2022). JMSE, 10(11). DOI: `10.3390/jmse10111559`
21. Zhang, Y., Zhang, H., Liu, J., Zhang, S., Liu, Z., Lyu, E., et al. (2022). *Submarine pipeline tracking technology based on AUVs with forward looking sonar*. Applied Ocean Research. DOI: `10.1016/j.apor.2022.103128`
22. *Syn2Real Domain Generalization for Underwater Mine-like Object Detection Using Side-Scan Sonar* (2024/2025). IEEE GRSL. DOI: `10.1109/LGRS.2025.3550037` / `10.48550/arXiv.2410.12953`
23. *Achieving Domain Generalization for Underwater Object Detection by Domain Mixup and Contrastive Learning* (2023). Neurocomputing, 528, 20–34. DOI: `10.1016/j.neucom.2023.01.044`
24. *Unsupervised Domain Transfer for Task Automation in Unmanned Underwater Vehicle Intervention Operations* (2022). IEEE JOE, 47(2), 312–321. DOI: `10.1109/JOE.2021.3126016`
25. *Training Marine Species Object Detectors with Synthetic Images and Unsupervised Domain Adaptation* (2025). Frontiers in Marine Science, 12, 1581778. DOI: `10.3389/fmars.2025.1581778`
26. Li, H., et al. (2025). *A crack detection system for underwater marine structures based on an improved YOLOv12 model*. Ocean Engineering. DOI: `10.1016/j.oceaneng.2025.123495`
27. Huang, et al. (2024). Underwater structural crack detection via improved YOLOv9-OREPA. Sensors, 24(18), 5981. DOI: `10.3390/s24185981`
28. *Finite-Time ESO-based Fault Tolerant Control for AUV with Unknown Thruster Fault* (2022). JMSE, 10(11), 1624. DOI: `10.3390/jmse10111624`
29. Li, Z., Wang, M., Ma, G., & Zou, T. (2023). *Adaptive reinforcement learning fault-tolerant control for AUVs with thruster faults based on the integral extended state observer*. Ocean Engineering, 271, 113722. DOI: `10.1016/j.oceaneng.2023.113722`
30. *Fault-Tolerant Control of Autonomous Underwater Vehicle Actuators Based on Takagi and Sugeno Fuzzy and Pseudo-Inverse Quadratic Programming under Constraints* (2024). MCA, 29(3), 39. DOI: `10.3390/mca29030039`
31. *Energy-efficient route planning for subsea pipeline inspections using resident AUVs (Chinese Postman Problem)* (2025/online 2024). Ocean Engineering. DOI: `10.1016/j.oceaneng.2024.119756`
32. Hu, et al. (2024). *Enhancing Underwater Image via Color-Cast Correction and Luminance Fusion*. IEEE JOE, 49(1), 15–29. DOI: `10.1109/JOE.2023.3306591`
33. *A Reinforcement Learning Paradigm of Configuring Visual Enhancement for Object Detection in Underwater Scenes* (2023). IEEE JOE, 48(2), 443–461. DOI: `10.1109/JOE.2022.3226202`
34. Berlinger, F., Gauci, M., & Nagpal, R. (2021). *Implicit coordination for 3D underwater collective behaviors in a fish-inspired robot swarm*. Science Robotics. DOI: `10.1126/scirobotics.abd8668`
35. *In-line swimming dynamics revealed by fish interacting with a robotic mechanism* (2023). eLife. DOI: `10.7554/eLife.81392`
36. *Hydrodynamics of body-body interactions in dense synchronous elongated fish schools* (2023). Physics of Fluids. DOI: `10.1063/5.0142950`
37. *Cooperative collision avoidance control of servo/IPMC driven robotic fish with back-relaxation effect* (2021). IEEE RA-L. DOI: `10.1109/LRA.2021.3058862`
38. Zhu, Z., Zhang, J., Xue, Y., & Qin, H. (2025/2024). *Obstacle Avoidance Control of Autonomous Undersea Vehicle Based on DVFH+ in Ocean Current Environment*. Journal of Unmanned Undersea Systems. DOI: `10.11993/j.issn.2096-3920.2024-0077`
