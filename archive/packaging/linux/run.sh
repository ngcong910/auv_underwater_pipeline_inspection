#!/usr/bin/env bash
set -euo pipefail

# Portable launcher for the prebuilt Linux MOLA AUV / ROV Stonefish simulator package.
# Works from any directory (including paths containing spaces).

PKG_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BIN="$PKG_ROOT/bin/mola_pipeline_sim"
SIM_PKG="$PKG_ROOT/mola_auv_sim"
SHADER_DIR="$PKG_ROOT/share/Stonefish/shaders"

export STONEFISH_SHADER_PATH="$SHADER_DIR/"
export LD_LIBRARY_PATH="$PKG_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SDL_VIDEODRIVER="${SDL_VIDEODRIVER:-x11}"

if [ "${USE_PRIME:-0}" = "1" ]; then
    export __NV_PRIME_RENDER_OFFLOAD=1
    export __GLX_VENDOR_LIBRARY_NAME=nvidia
fi

print_help() {
    cat <<'EOF'
MOLA AUV / ROV Underwater Pipeline Inspection Simulator (Ubuntu 24.04 portable bundle)

Usage:
  ./run.sh [scene] [quality] [extra flags...]
  ./run.sh --check
  ./run.sh --help

Scenes:
  network      292.7 m multi-branch pipeline network, 360 defects, 264 fish (default)
  reef2        Upgraded sloped coral reef (8 bommies, arch, 2,500 corals, 127 fish, 164 m curved pipe)
  inspection   82 m single pipeline inspection scene with 16 defects
  reef         Original clear sunlit coral reef showcase (153 fish)
  gallery      1,200-defect inspection gallery (auto-enables --free-cam)
  pipeline     Minimal MBARI pipeline scene
  ocean        Open ocean test scene

Quality presets:
  high         1600x900, shadows/AO/SSR/AA, full fish count (default; ~2.0 GB VRAM on network)
  medium       Balanced quality
  low          Reduced shadows and effects
  minimal      1024x576, compressed/capped textures, 60 fish (~0.40-0.72 GB VRAM; ideal for 2-4 GB GPUs)

Robot selection:
  Default        White 8-thruster robot (no arms, used across all scenes with <scene>_white.scn)
  <scene>_rov    ROV shell with two manipulator arms (or ROBOT=rov)
  <scene>_mola   Original MOLA AUV body (or ROBOT=mola)
  <scene>_white  Explicitly select the white 8-thruster robot (or ROBOT=white)

Useful flags:
  --auto                    Enable autonomous pipeline tracking
  --free-cam                Start in 6-DOF free camera mode (press V in-app to toggle)
  --detector ai|classic|both  Use ONNX AI v3 defect detector (auto-wired to defect_detector_v3.onnx)
  --pipe-tracker ai|classic   Use ONNX pipe segmentation tracker (pipe_seg.onnx)
  --physical-water          Disable showcase vivid water colors in reef scene
  --no-pip                  Hide PiP camera/sonar inset to save VRAM/FPS
  --tex-compress 2          Also compress normal maps for even lower VRAM
  --exit-after <seconds>    Automatically exit after N simulated seconds

Hybrid GPU laptops (Intel/AMD + NVIDIA):
  USE_PRIME=1 ./run.sh network high

Examples:
  ./run.sh --check
  ./run.sh network high
  ./run.sh network high --auto --free-cam --detector ai
  ./run.sh inspection minimal
  ./run.sh network_mola high
EOF
}

run_check() {
    echo "=== MOLA AUV Linux Package Environment Check ==="
    if [ -f "$PKG_ROOT/VERSION" ]; then
        cat "$PKG_ROOT/VERSION"
        echo ""
    fi
    echo "Package root : $PKG_ROOT"
    echo "Binary       : $BIN"
    echo "Shader path  : $STONEFISH_SHADER_PATH"

    local status=0

    if [ ! -x "$BIN" ]; then
        echo "[FAIL] Simulator binary missing or not executable: $BIN"
        status=1
    else
        echo "[OK]   Simulator binary found"
    fi

    if [ ! -f "$SHADER_DIR/jerlov.dat" ]; then
        echo "[FAIL] Stonefish shaders missing in $SHADER_DIR"
        status=1
    else
        echo "[OK]   Stonefish shaders found ($SHADER_DIR)"
    fi

    if [ ! -d "$SIM_PKG/scenarios" ]; then
        echo "[FAIL] Scenario directory missing: $SIM_PKG/scenarios"
        status=1
    else
        echo "[OK]   Scenarios directory found"
    fi

    if [ -f "$PKG_ROOT/ai/models/defect_detector_v3.onnx" ] && [ -f "$PKG_ROOT/ai/models/pipe_seg.onnx" ]; then
        echo "[OK]   AI ONNX models found (defect_detector_v3.onnx + pipe_seg.onnx)"
    else
        echo "[WARN] AI ONNX models incomplete in $PKG_ROOT/ai/models/"
    fi

    echo "--- Shared libraries (ldd) ---"
    if [ -x "$BIN" ]; then
        local ldd_out
        ldd_out="$(ldd "$BIN" 2>&1 || true)"
        local missing
        missing="$(printf '%s\n' "$ldd_out" | grep 'not found' || true)"
        if [ -n "$missing" ]; then
            echo "[FAIL] Missing shared libraries:"
            printf '%s\n' "$missing"
            echo ""
            echo "Install required Ubuntu 24.04 runtime packages with:"
            echo "  sudo apt-get update && sudo apt-get install -y libsdl2-2.0-0 libfreetype6 libgomp1 libgl1"
            status=1
        else
            echo "[OK]   All shared libraries resolved (0 not found)"
            printf '%s\n' "$ldd_out" | grep -E 'libStonefish|libonnxruntime|libSDL2|libfreetype|libgomp|libGL' || true
        fi
    fi

    echo "--- OpenGL / GPU ---"
    if command -v glxinfo >/dev/null 2>&1; then
        if [ -n "${DISPLAY:-}" ]; then
            local gl_info
            gl_info="$(glxinfo -B 2>/dev/null || true)"
            if [ -n "$gl_info" ]; then
                printf '%s\n' "$gl_info" | grep -E 'OpenGL vendor|OpenGL renderer|OpenGL core profile version|OpenGL version string' || true
                local gl_ver
                gl_ver="$(printf '%s\n' "$gl_info" | awk -F': ' '/OpenGL core profile version string|OpenGL version string/{print $2; exit}' | grep -oE '[0-9]+\.[0-9]+' | head -n1 || true)"
                if [ -n "$gl_ver" ]; then
                    local major="${gl_ver%%.*}"
                    local minor="${gl_ver#*.}"
                    if [ "$major" -gt 4 ] || { [ "$major" -eq 4 ] && [ "$minor" -ge 3 ]; }; then
                        echo "[OK]   OpenGL $gl_ver >= 4.3"
                    else
                        echo "[WARN] OpenGL $gl_ver detected; Stonefish requires OpenGL >= 4.3"
                    fi
                fi
            else
                echo "[WARN] glxinfo returned no OpenGL info (check DISPLAY / GPU driver)"
            fi
        else
            echo "[INFO] DISPLAY is not set (headless session); skipping live OpenGL probe."
        fi
    else
        echo "[INFO] glxinfo not installed (optional: sudo apt-get install -y mesa-utils to inspect GPU/OpenGL)."
    fi

    echo "--- Bundled scene assets ---"
    [ -d "$SIM_PKG/data/mola_auv" ] && [ -d "$SIM_PKG/data/rov_arms" ] && echo "[OK]   Core scenes (inspection, reef, pipeline, ocean)" || echo "[WARN] Core assets missing"
    [ -d "$SIM_PKG/data/reef2/mesh" ] && echo "[OK]   Upgraded coral reef assets (reef2)" || echo "[INFO] reef2 assets not installed"
    [ -d "$SIM_PKG/data/network/mesh" ] && echo "[OK]   Network assets (network)" || echo "[INFO] Network assets not installed (extract assets-network.tar.gz here to enable 'network')"
    [ -d "$SIM_PKG/data/pipe500/mesh" ] && echo "[OK]   500m pipeline assets (pipe500)" || echo "[INFO] pipe500 assets not installed"
    [ -d "$SIM_PKG/data/gallery" ] && echo "[OK]   Gallery assets (gallery)" || echo "[INFO] Gallery assets not installed (extract assets-gallery.tar.gz here to enable 'gallery')"

    return "$status"
}

case "${1:-}" in
    -h|--help)
        print_help
        exit 0
        ;;
    --check)
        run_check
        exit $?
        ;;
esac

if [ ! -x "$BIN" ]; then
    echo "[ERROR] Simulator binary not found: $BIN" >&2
    exit 1
fi

SCENE="${1:-network}"
QUALITY="${2:-high}"
shift $(($# >= 2 ? 2 : $#)) || true

# Robot selection rules:
# - Default: white 8-thruster robot (no arms) wherever <scene>_white.scn exists
# - <scene>_rov or ROBOT=rov: ROV shell with two manipulator arms
# - <scene>_mola or ROBOT=mola: original MOLA AUV body
# - <scene>_white or ROBOT=white: explicitly white 8-thruster robot
ROBOT_MODE="${ROBOT:-white}"
if [[ "$SCENE" == *_mola ]]; then
    ROBOT_MODE="mola"
    SCENE="${SCENE%_mola}"
elif [[ "$SCENE" == *_rov ]]; then
    ROBOT_MODE="rov"
    SCENE="${SCENE%_rov}"
elif [[ "$SCENE" == *_white ]]; then
    ROBOT_MODE="white"
    SCENE="${SCENE%_white}"
fi

case "$SCENE" in
    network)    SCN_PATH="$SIM_PKG/scenarios/pipeline_network.scn" ;;
    pipe500|500m) SCN_PATH="$SIM_PKG/scenarios/pipeline_500m.scn" ;;
    gallery)    SCN_PATH="$SIM_PKG/scenarios/defect_gallery.scn" ;;
    reef)       SCN_PATH="$SIM_PKG/scenarios/coral_reef.scn" ;;
    reef2)      SCN_PATH="$SIM_PKG/scenarios/coral_reef2.scn" ;;
    inspection) SCN_PATH="$SIM_PKG/scenarios/pipeline_inspection.scn" ;;
    trainval)   SCN_PATH="$SIM_PKG/scenarios/dataset_trainval.scn" ;;
    test)       SCN_PATH="$SIM_PKG/scenarios/dataset_test.scn" ;;
    test_hard)  SCN_PATH="$SIM_PKG/scenarios/dataset_test_hard.scn" ;;
    pipeline)   SCN_PATH="$SIM_PKG/scenarios/pipeline.scn" ;;
    ocean)      SCN_PATH="$SIM_PKG/scenarios/ocean.scn" ;;
    *)
        if [ -f "$SCENE" ]; then
            SCN_PATH="$SCENE"
        else
            SCN_PATH="$SIM_PKG/scenarios/$SCENE.scn"
        fi
        ;;
esac

# Verify required assets exist before launching Stonefish
if [ "$SCENE" = "network" ] && [ ! -d "$SIM_PKG/data/network/mesh" ]; then
    echo "[ERROR] Scene 'network' assets are not installed in $SIM_PKG/data/network/." >&2
    echo "        Extract the matching *-assets-network.tar.gz archive into '$PKG_ROOT' and retry." >&2
    exit 1
fi
if [ "$SCENE" = "gallery" ] && [ ! -d "$SIM_PKG/data/gallery" ]; then
    echo "[ERROR] Scene 'gallery' assets are not installed in $SIM_PKG/data/gallery/." >&2
    echo "        Extract the matching *-assets-gallery.tar.gz archive into '$PKG_ROOT' and retry." >&2
    exit 1
fi
if { [ "$SCENE" = "trainval" ] || [ "$SCENE" = "test" ] || [ "$SCENE" = "test_hard" ]; } && [ ! -d "$SIM_PKG/data/dataset_trainval" ]; then
    echo "[ERROR] Dataset scene '$SCENE' assets are not included in this portable runtime package." >&2
    echo "        To generate datasets, clone the GitHub repository and run tools/generate_dataset_scenes.py." >&2
    exit 1
fi

if [ "$ROBOT_MODE" = "white" ] && [ -f "${SCN_PATH%.scn}_white.scn" ]; then
    SCN_PATH="${SCN_PATH%.scn}_white.scn"
    echo "[run] robot: White 8-thruster (no arms) | scene file: $(basename "$SCN_PATH")"
elif [ "$ROBOT_MODE" = "rov" ] && [ -f "${SCN_PATH%.scn}_rov.scn" ]; then
    SCN_PATH="${SCN_PATH%.scn}_rov.scn"
    echo "[run] robot: ROV with arms | scene file: $(basename "$SCN_PATH")"
else
    if [ "$ROBOT_MODE" = "rov" ]; then
        echo "[run] robot: MOLA (original — scene '$SCENE' has no _rov variant) | scene file: $(basename "$SCN_PATH")"
    else
        echo "[run] robot: MOLA (original) | scene file: $(basename "$SCN_PATH")"
    fi
fi

if [ ! -f "$SCN_PATH" ]; then
    echo "[ERROR] Scenario file not found: $SCN_PATH" >&2
    echo "        Run './run.sh --help' to list available scenes." >&2
    exit 1
fi

EXTRA_ARGS=("$@")
JOINED=" ${EXTRA_ARGS[*]:-} "

WP_FILE=""
case "$SCENE" in
    network)    WP_FILE="$PKG_ROOT/config/network_waypoints.csv" ;;
    pipe500|500m) WP_FILE="$PKG_ROOT/config/pipe500_waypoints.csv" ;;
    reef2)      WP_FILE="$PKG_ROOT/config/reef2_waypoints.csv" ;;
    inspection) WP_FILE="$PKG_ROOT/config/pipeline_waypoints.csv" ;;
    trainval)   WP_FILE="$PKG_ROOT/config/dataset_trainval_waypoints.csv" ;;
    test|test_hard) WP_FILE="$PKG_ROOT/config/dataset_test_waypoints.csv" ;;
esac
if [ -n "$WP_FILE" ] && [ -f "$WP_FILE" ] && [[ "$JOINED" != *" --waypoints "* ]]; then
    EXTRA_ARGS+=("--waypoints" "$WP_FILE")
fi
if [ "$SCENE" = "network" ] && [[ "$JOINED" != *" --turbidity-zones "* ]] && [ -f "$PKG_ROOT/config/turbidity_zones.json" ]; then
    EXTRA_ARGS+=("--turbidity-zones" "$PKG_ROOT/config/turbidity_zones.json")
fi
if { [ "$SCENE" = "inspection" ] || [ "$SCENE" = "network" ] || [ "$SCENE" = "pipe500" ] || [ "$SCENE" = "500m" ]; } && [[ "$JOINED" != *" --report-dir "* ]]; then
    mkdir -p "$PKG_ROOT/reports"
    EXTRA_ARGS+=("--report-dir" "$PKG_ROOT/reports")
fi
if [ "$SCENE" = "reef" ] || [ "$SCENE" = "reef2" ]; then
    [[ "$JOINED" == *" --jerlov "* ]] || EXTRA_ARGS+=("--jerlov" "0.0")
    [[ "$JOINED" == *" --sun-elev "* ]] || EXTRA_ARGS+=("--sun-elev" "68")
    [[ "$JOINED" == *" --physical-water "* ]] || EXTRA_ARGS+=("--vivid")
fi
if [ "$SCENE" = "gallery" ] && [[ "$JOINED" != *" --free-cam "* ]]; then
    EXTRA_ARGS+=("--free-cam")
fi

# Always wire bundled AI v3 detector & pipe segmentation models unless overridden
if [[ "$JOINED" != *" --onnx-det "* ]] && [ -f "$PKG_ROOT/ai/models/defect_detector_v3.onnx" ]; then
    EXTRA_ARGS+=("--onnx-det" "$PKG_ROOT/ai/models/defect_detector_v3.onnx")
fi
if [[ "$JOINED" != *" --onnx-seg "* ]] && [ -f "$PKG_ROOT/ai/models/pipe_seg.onnx" ]; then
    EXTRA_ARGS+=("--onnx-seg" "$PKG_ROOT/ai/models/pipe_seg.onnx")
fi

exec "$BIN" "$SIM_PKG" "$SCN_PATH" "$QUALITY" "${EXTRA_ARGS[@]}"
