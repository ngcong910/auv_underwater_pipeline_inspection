#!/usr/bin/env bash
# Source this file to use the project-local Stonefish and ROS workspace.
AUV_SIM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/lyrical/setup.bash
source "$AUV_SIM_ROOT/mbari_vehicles_sim/stonefish_ws/install/setup.bash"
export CMAKE_PREFIX_PATH="$AUV_SIM_ROOT/install:${CMAKE_PREFIX_PATH:-}"
export LD_LIBRARY_PATH="$AUV_SIM_ROOT/install/lib:${LD_LIBRARY_PATH:-}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-87}"
export ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}"
