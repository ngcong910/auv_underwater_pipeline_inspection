#!/usr/bin/env bash
set -euo pipefail

# Idempotent Ubuntu 24.04 / 26.04 dependency installer for Stonefish 1.6 + Python tools (+ optional ROS 2).
# Usage:
#   ./install_ros2_deps.sh              # installs Stonefish C++ + Python deps (+ ROS 2 packages if /opt/ros exists)
#   INSTALL_ROS2=1 ./install_ros2_deps.sh  # also adds apt ROS 2 repo and installs ros-<distro>-desktop

echo "[1/3] Installing Stonefish 1.6 build libraries & Python scientific stack..."
sudo apt-get update
sudo apt-get install -y \
    build-essential cmake ninja-build git pkg-config curl gnupg lsb-release \
    libglm-dev libsdl2-dev libfreetype6-dev libgl-dev \
    python3 python3-pip python3-numpy python3-opencv python3-scipy python3-yaml python3-pil

DISTRO="${ROS_DISTRO:-}"
if [ -z "$DISTRO" ]; then
    for d in lyrical kilted jazzy iron humble; do
        if [ -f "/opt/ros/$d/setup.bash" ]; then
            DISTRO="$d"
            break
        fi
    done
fi

if [ -z "$DISTRO" ] && [ "${INSTALL_ROS2:-0}" = "1" ]; then
    CODENAME="$(. /etc/os-release && echo "${VERSION_CODENAME:-noble}")"
    case "$CODENAME" in
        noble) DISTRO="jazzy" ;;
        plucky) DISTRO="kilted" ;;
        resolute) DISTRO="lyrical" ;;
        *) DISTRO="jazzy" ;;
    esac
    echo "[2/3] Adding official ROS 2 apt repository for Ubuntu $CODENAME -> ros-$DISTRO..."
    sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
        -o /usr/share/keyrings/ros-archive-keyring.gpg
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $CODENAME main" | \
        sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null
    sudo apt-get update
    sudo apt-get install -y "ros-$DISTRO-desktop"
fi

if [ -n "$DISTRO" ]; then
    echo "[3/3] Installing ROS 2 ($DISTRO) vision & build tools..."
    sudo apt-get install -y \
        python3-colcon-common-extensions python3-rosdep \
        "ros-$DISTRO-cv-bridge" "ros-$DISTRO-vision-opencv" "ros-$DISTRO-image-transport" \
        "ros-$DISTRO-pcl-conversions" "ros-$DISTRO-pcl-ros" "ros-$DISTRO-joy" || true
    echo "Ready for BOTH ./build_native.sh (ROS 2) and ./build_standalone_linux.sh (Standalone)."
else
    echo "[3/3] No ROS 2 installed (set INSTALL_ROS2=1 to install). Ready for ./build_standalone_linux.sh!"
fi
