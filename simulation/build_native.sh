#!/usr/bin/env bash
set -e
AUV_SIM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cmake -S "$AUV_SIM_ROOT" -B "$AUV_SIM_ROOT/build"  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF  -DCMAKE_INSTALL_PREFIX="$AUV_SIM_ROOT/install" '-DCMAKE_CXX_FLAGS=-include algorithm'
cmake --build "$AUV_SIM_ROOT/build" --parallel 4
cmake --install "$AUV_SIM_ROOT/build"
source /opt/ros/lyrical/setup.bash
export CMAKE_PREFIX_PATH="$AUV_SIM_ROOT/install:${CMAKE_PREFIX_PATH:-}"
export CMAKE_BUILD_PARALLEL_LEVEL=4
cd "$AUV_SIM_ROOT/mbari_vehicles_sim/stonefish_ws"
colcon build --executor sequential --packages-up-to mola_auv_sim mola_auv_control  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF '-DCMAKE_CXX_FLAGS=-include algorithm'
