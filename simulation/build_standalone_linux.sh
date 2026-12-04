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

# Optional AI (ONNX Runtime, CPU):  WITH_ONNX=1 ./build_standalone_linux.sh
# Downloads the official prebuilt C++ package once into simulation/third_party/ and links against it.
# To use your own copy instead:      ONNXRUNTIME_ROOT=/path/to/onnxruntime ./build_standalone_linux.sh
ORT_VERSION="${ORT_VERSION:-1.23.2}"
if [ "${WITH_ONNX:-0}" = "1" ] && [ -z "${ONNXRUNTIME_ROOT:-}" ]; then
    case "$(uname -m)" in
        x86_64)  ORT_ARCH="x64" ;;
        aarch64) ORT_ARCH="aarch64" ;;
        *) echo "WITH_ONNX=1: unsupported CPU $(uname -m); set ONNXRUNTIME_ROOT yourself." >&2; exit 1 ;;
    esac
    ORT_DIR="$SIM_ROOT/third_party/onnxruntime-linux-$ORT_ARCH-$ORT_VERSION"
    if [ ! -f "$ORT_DIR/lib/libonnxruntime.so" ]; then
        echo "[ONNX] Downloading ONNX Runtime $ORT_VERSION ($ORT_ARCH)..."
        mkdir -p "$SIM_ROOT/third_party"
        curl -fL "https://github.com/microsoft/onnxruntime/releases/download/v$ORT_VERSION/onnxruntime-linux-$ORT_ARCH-$ORT_VERSION.tgz" \
            | tar -xz -C "$SIM_ROOT/third_party"
    fi
    export ONNXRUNTIME_ROOT="$ORT_DIR"
fi
if [ -n "${ONNXRUNTIME_ROOT:-}" ]; then
    echo "[ONNX] Using ONNX Runtime at $ONNXRUNTIME_ROOT"
    # A build directory configured earlier without ONNX keeps "not found" in its cache: clear those two entries.
    if [ -f "$SIM_ROOT/mola_standalone/build/CMakeCache.txt" ]; then
        sed -i '/^ONNXRUNTIME_INC:/d;/^ONNXRUNTIME_LIB:/d' "$SIM_ROOT/mola_standalone/build/CMakeCache.txt"
    fi
fi

echo "[2/3] Building standalone Linux MOLA simulator..."
cmake -S "$SIM_ROOT/mola_standalone" -B "$SIM_ROOT/mola_standalone/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$SIM_ROOT/install"
cmake --build "$SIM_ROOT/mola_standalone/build" --parallel "$JOBS"

REPO_ROOT="$(cd -- "$SIM_ROOT/.." && pwd)"
DATA_DIR="$SIM_ROOT/mbari_vehicles_sim/stonefish_ws/src/MOLA_AUV/mola_auv_sim/data"
if [ ! -d "$DATA_DIR/network/mesh" ] || [ ! -d "$DATA_DIR/defects_v2" ]; then
    echo "[3/3] Generating procedural 3D meshes & PBR textures (network 292.7m, 1200 defects, 264 fish)..."
    (cd "$REPO_ROOT" && python3 tools/gen_pipeline_network.py --seed 42)
    (cd "$REPO_ROOT" && python3 tools/gen_fish_assets.py --seed 42)
    (cd "$REPO_ROOT" && python3 tools/gen_defects.py --seed 42)
else
    echo "[3/3] Procedural 3D assets already present in $DATA_DIR (skipping)."
fi

echo "Built Linux binary: $SIM_ROOT/mola_standalone/build/mola_pipeline_sim"
echo "Run 292.7m Network: ./run_standalone_linux.sh network high"
echo "Run Defect Gallery: ./run_standalone_linux.sh gallery high --free-cam"
