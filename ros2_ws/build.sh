#!/usr/bin/env bash
# Build Stonefish (only when it is missing) and the ROS 2 workspace.
#
#   bash ros2_ws/build.sh                                 everything
#   bash ros2_ws/build.sh --packages-select auv_control   one package, after a change of its files
#   JOBS=2 bash ros2_ws/build.sh                          fewer parallel jobs, for little memory
#   REBUILD_STONEFISH=1 bash ros2_ws/build.sh             after a change in simulation/stonefish
#
# All arguments are passed on to "colcon build".  Nothing is installed on the system.
#
# There is no "set -u" on purpose: the setup files of ROS 2 read variables that do not exist.
set -eo pipefail

WORKSPACE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$WORKSPACE/.." && pwd)"
STONEFISH="$ROOT/simulation/stonefish"
PREFIX="$STONEFISH/install"
CONFIG="lib/cmake/Stonefish/StonefishConfig.cmake"

say() { printf '[build] %s\n' "$*"; }
fail() { printf '[build] ERROR: %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- ROS 2
if [ -z "$ROS_DISTRO" ] || [ ! -f "/opt/ros/$ROS_DISTRO/setup.bash" ]; then
    ROS_DISTRO=""
    for name in lyrical kilted jazzy; do
        if [ -f "/opt/ros/$name/setup.bash" ]; then
            ROS_DISTRO="$name"
            break
        fi
    done
fi
[ -n "$ROS_DISTRO" ] || fail "no ROS 2 found in /opt/ros.  Install ROS 2 Lyrical first (see ros2_ws/README.md)."
export ROS_DISTRO
[ "$ROS_DISTRO" = lyrical ] || say "NOTE: the workspace is made for ROS 2 Lyrical, found $ROS_DISTRO"

# ---------------------------------------------------------------- packages of the system
NEEDED=(
    build-essential cmake libglm-dev libsdl2-dev libfreetype-dev libgl-dev libpcl-dev
    python3-colcon-common-extensions python3-numpy python3-yaml python3-pil python3-opencv
    "ros-$ROS_DISTRO-pcl-conversions" "ros-$ROS_DISTRO-image-transport"
    "ros-$ROS_DISTRO-vision-msgs" "ros-$ROS_DISTRO-visualization-msgs"
    "ros-$ROS_DISTRO-tf2-ros" "ros-$ROS_DISTRO-diagnostic-msgs"
)
MISSING=()
if command -v dpkg-query > /dev/null; then
    for package in "${NEEDED[@]}"; do
        status="$(dpkg-query -W -f='${db:Status-Status}' "$package" 2> /dev/null || true)"
        [ "$status" = installed ] || MISSING+=("$package")
    done
fi
if [ "${#MISSING[@]}" -gt 0 ]; then
    say "these packages do not seem to be installed; if the build fails, run"
    say "  sudo apt install ${MISSING[*]}"
fi
command -v cmake > /dev/null || fail "cmake is missing: sudo apt install cmake build-essential"
command -v colcon > /dev/null || fail "colcon is missing: sudo apt install python3-colcon-common-extensions"
if [ -n "$CONDA_PREFIX" ]; then
    say "NOTE: a conda environment is active.  If Python packages are not found: conda deactivate"
fi

# ---------------------------------------------------------------- parallel jobs: 2 GB of memory each
if [ -z "$JOBS" ]; then
    JOBS="$(nproc)"
    free="$(awk '/^MemAvailable/ {print int($2 / 2000000)}' /proc/meminfo 2> /dev/null || true)"
    if [ -n "$free" ] && [ "$free" -lt "$JOBS" ]; then
        JOBS="$(( free > 0 ? free : 1 ))"
    fi
fi
say "ROS 2 $ROS_DISTRO, $JOBS parallel job(s)"

# ---------------------------------------------------------------- Stonefish
if [ -f "$ROOT/simulation/install/$CONFIG" ]; then
    say "NOTE: simulation/install contains Stonefish from the previous layout of this repository."
    say "      It is NOT used any more.  The library is built once in simulation/stonefish/install;"
    say "      after that you can delete the old folders simulation/install and simulation/build."
fi
if [ ! -f "$PREFIX/$CONFIG" ] || [ "$REBUILD_STONEFISH" = 1 ]; then
    say "building Stonefish, this takes some minutes"
    # GCC 15 needs <algorithm> in some files of the library; the flag avoids a change of its sources.
    cmake -S "$STONEFISH" -B "$STONEFISH/build" \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_TESTS=OFF \
        -DCMAKE_INSTALL_PREFIX="$PREFIX" \
        '-DCMAKE_CXX_FLAGS=-include algorithm'
    cmake --build "$STONEFISH/build" --parallel "$JOBS"
    cmake --install "$STONEFISH/build"
else
    say "Stonefish is already installed in simulation/stonefish/install"
fi

# ---------------------------------------------------------------- workspace
# shellcheck disable=SC1090
source "/opt/ros/$ROS_DISTRO/setup.bash"
export CMAKE_PREFIX_PATH="$PREFIX:$CMAKE_PREFIX_PATH"
export CMAKE_BUILD_PARALLEL_LEVEL="$JOBS"
cd "$WORKSPACE"
# The link path stays in the programs, so that they find libStonefish.so without LD_LIBRARY_PATH.
colcon build --executor sequential "$@" \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON '-DCMAKE_CXX_FLAGS=-include algorithm'

say "done.  In every new terminal:"
say "  source $WORKSPACE/install/setup.bash"
say "First start:"
say "  python3 $ROOT/simulation/scripts/generate_pipeline.py --preset development   (once)"
say "  ros2 launch auv_bringup manual.launch.py"
