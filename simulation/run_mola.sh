#!/usr/bin/env bash
set -e
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
AUV_SCENE="${1:-pipeline}"
AUV_QUALITY="${2:-medium}"
case "$AUV_SCENE" in
 pipeline)
   export STONEFISH_VIEW_CENTER="2 0 6.8"
   AUV_SCN="pipeline.scn"
   ;;
 ocean)
   export STONEFISH_VIEW_CENTER="0 0 2"
   AUV_SCN="ocean.scn"
   ;;
 inspection)
   export STONEFISH_VIEW_CENTER="4 0 28.6"
   AUV_SCN="pipeline_inspection.scn"
   AUV_QUALITY="${2:-high}"
   ;;
 trainval)
   export STONEFISH_VIEW_CENTER="4 0 28.6"
   AUV_SCN="dataset_trainval.scn"
   AUV_QUALITY="${2:-high}"
   ;;
 test)
   export STONEFISH_VIEW_CENTER="4 0 28.9"
   AUV_SCN="dataset_test.scn"
   AUV_QUALITY="${2:-high}"
   ;;
 test_hard)
   export STONEFISH_VIEW_CENTER="4 0 28.9"
   AUV_SCN="dataset_test_hard.scn"
   AUV_QUALITY="${2:-high}"
   ;;
 *) echo "Usage: $0 [pipeline|ocean|inspection|trainval|test|test_hard] [low|medium|high]" >&2; exit 2 ;;
esac
if [ "${USE_PRIME:-0}" = "1" ]; then
 export __NV_PRIME_RENDER_OFFLOAD=1
 export __GLX_VENDOR_LIBRARY_NAME=nvidia
fi
export SDL_VIDEODRIVER=x11
AUV_SHARE="$AUV_SIM_ROOT/mbari_vehicles_sim/stonefish_ws/install/mola_auv_sim/share/mola_auv_sim"
exec "$AUV_SIM_ROOT/mbari_vehicles_sim/stonefish_ws/install/stonefish_ros2/lib/stonefish_ros2/stonefish_simulator"  "$AUV_SHARE/data" "$AUV_SHARE/scenarios/$AUV_SCN" 100 1600 900 "$AUV_QUALITY"
