#!/usr/bin/env bash
# Source this file on Ubuntu Linux to activate project-local Stonefish 1.6 + ROS 2 workspace.
AUV_SIM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [ -z "${ROS_DISTRO:-}" ]; then
    for d in lyrical kilted jazzy iron humble; do
        if [ -f "/opt/ros/$d/setup.bash" ]; then
            export ROS_DISTRO="$d"
            break
        fi
    done
fi
if [ -n "${ROS_DISTRO:-}" ] && [ -f "/opt/ros/$ROS_DISTRO/setup.bash" ]; then
    # shellcheck disable=SC1090
    source "/opt/ros/$ROS_DISTRO/setup.bash"
fi
if [ -f "$AUV_SIM_ROOT/mbari_vehicles_sim/stonefish_ws/install/setup.bash" ]; then
    # shellcheck disable=SC1090
    source "$AUV_SIM_ROOT/mbari_vehicles_sim/stonefish_ws/install/setup.bash"
fi
export CMAKE_PREFIX_PATH="$AUV_SIM_ROOT/../../simulation/stonefish/install:${CMAKE_PREFIX_PATH:-}"
export LD_LIBRARY_PATH="$AUV_SIM_ROOT/../../simulation/stonefish/install/lib:${LD_LIBRARY_PATH:-}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-87}"
export ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}"
