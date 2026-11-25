#!/usr/bin/env bash
set -e
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
AUV_SCENE="${1:-pipeline}"
case "$AUV_SCENE" in
 pipeline) export STONEFISH_VIEW_CENTER="2 0 6.8" ;;
 ocean) export STONEFISH_VIEW_CENTER="0 0 2" ;;
 *) echo "Usage: $0 [pipeline|ocean]" >&2; exit 2 ;;
esac
export __NV_PRIME_RENDER_OFFLOAD=1
export __GLX_VENDOR_LIBRARY_NAME=nvidia
export SDL_VIDEODRIVER=x11
AUV_SHARE="$AUV_SIM_ROOT/mbari_vehicles_sim/stonefish_ws/install/mola_auv_sim/share/mola_auv_sim"
exec "$AUV_SIM_ROOT/mbari_vehicles_sim/stonefish_ws/install/stonefish_ros2/lib/stonefish_ros2/stonefish_simulator"  "$AUV_SHARE/data" "$AUV_SHARE/scenarios/$AUV_SCENE.scn" 100 1200 800 medium
