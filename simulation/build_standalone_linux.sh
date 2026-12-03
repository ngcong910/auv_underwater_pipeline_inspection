#!/usr/bin/env bash
set -euo pipefail

# Build Stonefish 1.6 (if not yet installed locally) + standalone MOLA C++17 simulator on Linux (no ROS required!)
SIM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
JOBS="${JOBS:-$(nproc)}"
if [ "$JOBS" -gt 12 ]; then JOBS=12; fi

if [ ! -f "$SIM_ROOT/install/lib/cmake/Stonefish/StonefishConfig.cmake" ]; then
    echo "[1/2] Building & installing Stonefish 1.6 into $SIM_ROOT/install (jobs=$JOBS)..."
    cmake -S "$SIM_ROOT" -B "$SIM_ROOT/build" \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_TESTS=OFF \
        -DCMAKE_INSTALL_PREFIX="$SIM_ROOT/install" \
        -DCMAKE_CXX_FLAGS="-include algorithm"
    cmake --build "$SIM_ROOT/build" --parallel "$JOBS"
    cmake --install "$SIM_ROOT/build"
else
    echo "[1/2] Found existing Stonefish 1.6 install in $SIM_ROOT/install (skipping)."
fi

echo "[2/2] Building standalone Linux MOLA simulator..."
cmake -S "$SIM_ROOT/mola_standalone" -B "$SIM_ROOT/mola_standalone/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$SIM_ROOT/install"
cmake --build "$SIM_ROOT/mola_standalone/build" --parallel "$JOBS"

echo "Built Linux binary: $SIM_ROOT/mola_standalone/build/mola_pipeline_sim"
