#!/usr/bin/env bash
set -euo pipefail

AUV_SIM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
JOBS="${JOBS:-$(nproc)}"
if [ "$JOBS" -gt 12 ]; then JOBS=12; fi

# Auto-detect installed ROS 2 distro unless ROS_DISTRO is already set
if [ -z "${ROS_DISTRO:-}" ]; then
    for d in lyrical kilted jazzy iron humble; do
        if [ -f "/opt/ros/$d/setup.bash" ]; then
            export ROS_DISTRO="$d"
            break
        fi
    done
fi
if [ -z "${ROS_DISTRO:-}" ] || [ ! -f "/opt/ros/$ROS_DISTRO/setup.bash" ]; then
    echo "ERROR: No ROS 2 installation found in /opt/ros/. Run ./install_ros2_deps.sh or build standalone via ./build_standalone_linux.sh" >&2
    exit 1
fi
echo "[build_native] Using ROS_DISTRO=$ROS_DISTRO, JOBS=$JOBS"

cmake -S "$AUV_SIM_ROOT" -B "$AUV_SIM_ROOT/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_TESTS=OFF \
    -DCMAKE_INSTALL_PREFIX="$AUV_SIM_ROOT/install" \
    '-DCMAKE_CXX_FLAGS=-include algorithm'
cmake --build "$AUV_SIM_ROOT/build" --parallel "$JOBS"
cmake --install "$AUV_SIM_ROOT/build"

# Build standalone C++17 app too (works without ROS 2 and runs paired S1-S4 collector natively on Linux)
cmake -S "$AUV_SIM_ROOT/mola_standalone" -B "$AUV_SIM_ROOT/mola_standalone/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$AUV_SIM_ROOT/install"
cmake --build "$AUV_SIM_ROOT/mola_standalone/build" --parallel "$JOBS"

# shellcheck disable=SC1090
source "/opt/ros/$ROS_DISTRO/setup.bash"
export CMAKE_PREFIX_PATH="$AUV_SIM_ROOT/install:${CMAKE_PREFIX_PATH:-}"
export CMAKE_BUILD_PARALLEL_LEVEL="$JOBS"
cd "$AUV_SIM_ROOT/mbari_vehicles_sim/stonefish_ws"
colcon build --executor sequential --packages-up-to mola_auv_sim mola_auv_control \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF '-DCMAKE_CXX_FLAGS=-include algorithm'
