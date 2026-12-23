# Third-party components

| Component | Licence | Where |
|---|---|---|
| Stonefish 1.6, Patryk Cieslak | GPL-3.0-or-later | `simulation/stonefish/` (`COPYING.txt`) |
| stonefish_ros2 1.6, upstream commit `96f0cbb` | GPL-3.0 | `ros2_ws/src/stonefish_ros2/` (`COPYING.txt`) |
| MBARI vehicles sim, commit `e2051805` | MIT | `archive/simulation/mbari_vehicles_sim/` (`LICENSE`) |
| Bullet, tinyxml2, tinyexpr | zlib or zlib-style | `simulation/stonefish/3rdparty/` (file headers) |
| rapidobj, tinyspline | MIT | `simulation/stonefish/3rdparty/` (file headers) |
| stb_image, stb_image_write | public domain | `simulation/stonefish/3rdparty/` (file headers) |
| ResourceManager, Johnny Borov | MIT | `simulation/stonefish/ResourceManager/` |
| Atmosphere shaders (E. Bruneton, INRIA) | BSD-style | `simulation/stonefish/Library/shaders/atmosphere.glsl` |

Not established from the files in this repository: licence texts of the Lato and Cooper Hewitt fonts,
of `glad.h`, and of the Sketchfab models used in `archive/`.

## Files changed by this project (notice required by the GPL)

- **Stonefish library**, changed before December 2026: `Library/src/core/GraphicalSimulationApp.cpp`
  (`STONEFISH_SHADER_PATH`), `Library/src/graphics/OpenGLContent.cpp` (texture compression, size limit,
  lazy loading and reuse through `STONEFISH_TEX_*`), `Library/src/graphics/OpenGLOcean.cpp`
  (`STONEFISH_ABSORPTION_SCALE`). The move to `simulation/stonefish/` changed no file.
- **stonefish_ros2**: `CMakeLists.txt` and `src/stonefish_ros2/ROS2SimulationManager.cpp` (build and run
  on ROS 2 Lyrical), `src/stonefish_simulator.cpp`, `src/stonefish_simulator_nogpu.cpp`,
  `src/stonefish_ros2/ROS2ConsoleSimulationApp.cpp` and
  `src/stonefish_ros2/ROS2GraphicalSimulationApp.cpp` (clean shutdown, `STONEFISH_VIEW_CENTER`).
