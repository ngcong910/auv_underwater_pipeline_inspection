#!/usr/bin/env bash
set -euo pipefail

# Launch standalone Linux MOLA simulator (identical CLI/hotkeys/dataset collector to Windows Native)
SIM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SIM_ROOT/.." && pwd)"
PKG_DIR="$SIM_ROOT/mbari_vehicles_sim/stonefish_ws/src/MOLA_AUV/mola_auv_sim"
BIN="$SIM_ROOT/mola_standalone/build/mola_pipeline_sim"

if [ ! -x "$BIN" ]; then
    echo "Binary not found: $BIN" >&2
    echo "Run ./simulation/build_standalone_linux.sh first." >&2
    exit 1
fi

SCENE="${1:-network}"
# Robot selection:
# - Default: white 8-thruster robot (no arms) wherever "<scene>_white.scn" exists.
# - "<scene>_rov" (or ROBOT=rov): ROV shell with two manipulator arms.
# - "<scene>_mola" (or ROBOT=mola): original MOLA AUV body.
# - "<scene>_white" (or ROBOT=white): explicitly select the white robot.
ROBOT_MODE="${ROBOT:-white}"
if [[ "$SCENE" == *_mola ]]; then ROBOT_MODE="mola"; SCENE="${SCENE%_mola}"
elif [[ "$SCENE" == *_rov ]]; then ROBOT_MODE="rov"; SCENE="${SCENE%_rov}"
elif [[ "$SCENE" == *_white ]]; then ROBOT_MODE="white"; SCENE="${SCENE%_white}"
fi
QUALITY="${2:-high}"
shift $(($# >= 2 ? 2 : $#)) || true

case "$SCENE" in
    network)    SCN_PATH="$PKG_DIR/scenarios/pipeline_network.scn" ;;
    pipe500|500m) SCN_PATH="$PKG_DIR/scenarios/pipeline_500m.scn" ;;
    gallery)    SCN_PATH="$PKG_DIR/scenarios/defect_gallery.scn" ;;
    reef)       SCN_PATH="$PKG_DIR/scenarios/coral_reef.scn" ;;
    reef2)      SCN_PATH="$PKG_DIR/scenarios/coral_reef2.scn" ;;
    inspection) SCN_PATH="$PKG_DIR/scenarios/pipeline_inspection.scn" ;;
    trainval)   SCN_PATH="$PKG_DIR/scenarios/dataset_trainval.scn" ;;
    test)       SCN_PATH="$PKG_DIR/scenarios/dataset_test.scn" ;;
    test_hard)  SCN_PATH="$PKG_DIR/scenarios/dataset_test_hard.scn" ;;
    pipeline)   SCN_PATH="$PKG_DIR/scenarios/pipeline.scn" ;;
    ocean)      SCN_PATH="$PKG_DIR/scenarios/ocean.scn" ;;
    *)
        if [ -f "$SCENE" ]; then SCN_PATH="$SCENE"
        else SCN_PATH="$PKG_DIR/scenarios/$SCENE.scn"
        fi
        ;;
esac
if [ "$ROBOT_MODE" = "white" ] && [ -f "${SCN_PATH%.scn}_white.scn" ]; then
    SCN_PATH="${SCN_PATH%.scn}_white.scn"
    echo "[run] robot: White 8-thruster (no arms) | scene file: $(basename "$SCN_PATH")"
elif [ "$ROBOT_MODE" = "rov" ] && [ -f "${SCN_PATH%.scn}_rov.scn" ]; then
    SCN_PATH="${SCN_PATH%.scn}_rov.scn"
    echo "[run] robot: ROV with arms | scene file: $(basename "$SCN_PATH")"
else
    echo "[run] robot: MOLA (original) | scene file: $(basename "$SCN_PATH")"
fi

EXTRA_ARGS=("$@")
JOINED=" ${EXTRA_ARGS[*]:-} "
WP_FILE=""
case "$SCENE" in
    network)    WP_FILE="$REPO_ROOT/config/network_waypoints.csv" ;;
    pipe500|500m) WP_FILE="$REPO_ROOT/config/pipe500_waypoints.csv" ;;
    reef2)      WP_FILE="$REPO_ROOT/config/reef2_waypoints.csv" ;;
    inspection) WP_FILE="$REPO_ROOT/config/pipeline_waypoints.csv" ;;
    trainval)   WP_FILE="$REPO_ROOT/config/dataset_trainval_waypoints.csv" ;;
    test|test_hard) WP_FILE="$REPO_ROOT/config/dataset_test_waypoints.csv" ;;
esac
if [ -n "$WP_FILE" ] && [ -f "$WP_FILE" ] && [[ "$JOINED" != *" --waypoints "* ]]; then
    EXTRA_ARGS+=("--waypoints" "$WP_FILE")
fi
if [ "$SCENE" = "network" ] && [[ "$JOINED" != *" --turbidity-zones "* ]] && [ -f "$REPO_ROOT/config/turbidity_zones.json" ]; then
    EXTRA_ARGS+=("--turbidity-zones" "$REPO_ROOT/config/turbidity_zones.json")
fi
if { [ "$SCENE" = "inspection" ] || [ "$SCENE" = "network" ]; } && [[ "$JOINED" != *" --report-dir "* ]]; then
    EXTRA_ARGS+=("--report-dir" "$REPO_ROOT/reports")
fi
# Coral reef showcase: clear, sunlit water unless the caller sets these
if [ "$SCENE" = "reef" ]; then
    [[ "$JOINED" == *" --jerlov "* ]] || EXTRA_ARGS+=("--jerlov" "0.0")
    [[ "$JOINED" == *" --sun-elev "* ]] || EXTRA_ARGS+=("--sun-elev" "68")
    [[ "$JOINED" == *" --physical-water "* ]] || EXTRA_ARGS+=("--vivid")
fi
if [ "$SCENE" = "reef2" ]; then
    [[ "$JOINED" == *" --jerlov "* ]] || EXTRA_ARGS+=("--jerlov" "0.0")
    [[ "$JOINED" == *" --sun-elev "* ]] || EXTRA_ARGS+=("--sun-elev" "68")
    [[ "$JOINED" == *" --physical-water "* ]] || EXTRA_ARGS+=("--vivid")
fi
if [ "$SCENE" = "gallery" ] && [[ "$JOINED" != *" --free-cam "* ]]; then
    EXTRA_ARGS+=("--free-cam")
fi

if [ "${USE_PRIME:-0}" = "1" ]; then
    export __NV_PRIME_RENDER_OFFLOAD=1
    export __GLX_VENDOR_LIBRARY_NAME=nvidia
fi
export SDL_VIDEODRIVER="${SDL_VIDEODRIVER:-x11}"
export LD_LIBRARY_PATH="$SIM_ROOT/../../simulation/stonefish/install/lib:${LD_LIBRARY_PATH:-}"

exec "$BIN" "$PKG_DIR" "$SCN_PATH" "$QUALITY" "${EXTRA_ARGS[@]}"
