#!/usr/bin/env bash
set -euo pipefail

# Build a self-contained "extract-and-run" Ubuntu 24.04 release bundle (.tar.gz + SHA256SUMS).
# Usage:
#   bash tools/package_linux_release.sh [version] [out_dir]
# Example:
#   bash tools/package_linux_release.sh 0.3.0 dist

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${1:-0.3.0-dev}"
OUT_DIR="${2:-$REPO_ROOT/dist}"
OUT_DIR="$(mkdir -p "$OUT_DIR" && cd -- "$OUT_DIR" && pwd)"

SIM_ROOT="$REPO_ROOT/simulation"
PKG_SRC="$SIM_ROOT/mbari_vehicles_sim/stonefish_ws/src/MOLA_AUV/mola_auv_sim"
BIN_SRC="$SIM_ROOT/mola_standalone/build/mola_pipeline_sim"
SF_ROOT="$REPO_ROOT/../simulation/stonefish"
SF_INSTALL="$SF_ROOT/install"
ORT_ROOT="${ONNXRUNTIME_ROOT:-$(ls -d "$SIM_ROOT"/third_party/onnxruntime-* 2>/dev/null | head -n1 || true)}"
ORT_VER="unknown"
if [ -n "$ORT_ROOT" ]; then
    ORT_VER="$(basename "$ORT_ROOT" | sed 's/^onnxruntime-//')"
fi

[ -x "$BIN_SRC" ] || { echo "[PKG] ERROR: binary not found: $BIN_SRC" >&2; exit 1; }
[ -d "$SF_INSTALL/lib" ] || { echo "[PKG] ERROR: Stonefish install lib not found: $SF_INSTALL/lib" >&2; exit 1; }
[ -d "$SF_INSTALL/share/Stonefish/shaders" ] || { echo "[PKG] ERROR: Stonefish shaders not found" >&2; exit 1; }
[ -n "$ORT_ROOT" ] && [ -d "$ORT_ROOT/lib" ] || { echo "[PKG] ERROR: ONNX Runtime lib not found" >&2; exit 1; }

BUNDLE_NAME="mola-auv-sim-${VERSION}"
ARCHIVE_BASE="${BUNDLE_NAME}-ubuntu24.04-x86_64"
WORK_TMP="$(mktemp -d)"
trap 'rm -rf "$WORK_TMP"' EXIT
STAGE="$WORK_TMP/$BUNDLE_NAME"

echo "[PKG] Staging bundle: $BUNDLE_NAME"
mkdir -p \
    "$STAGE/bin" \
    "$STAGE/lib" \
    "$STAGE/share/Stonefish/shaders" \
    "$STAGE/mola_auv_sim/scenarios" \
    "$STAGE/mola_auv_sim/data" \
    "$STAGE/config" \
    "$STAGE/ai/models" \
    "$STAGE/LICENSES"

# 1) Launcher, README, VERSION, LICENSES
cp "$REPO_ROOT/packaging/linux/run.sh" "$STAGE/run.sh"
sed -i 's/\r$//' "$STAGE/run.sh"
chmod +x "$STAGE/run.sh"

cp "$REPO_ROOT/packaging/linux/README_LINUX.md" "$STAGE/README_LINUX.md"

GIT_SHA="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
BUILD_DATE="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
cat > "$STAGE/VERSION" <<EOF
package: ${BUNDLE_NAME}
version: ${VERSION}
commit: ${GIT_SHA}
build_date_utc: ${BUILD_DATE}
platform: ubuntu-24.04-x86_64
stonefish: 1.6.0
onnxruntime: ${ORT_VER}
default_robot: white_8thruster_no_arms
EOF

cp "$SF_ROOT/COPYING.txt" "$STAGE/LICENSES/LICENSE_STONEFISH_GPLv3.txt"
[ -f "$SIM_ROOT/mbari_vehicles_sim/LICENSE" ] && cp "$SIM_ROOT/mbari_vehicles_sim/LICENSE" "$STAGE/LICENSES/LICENSE_MBARI_VEHICLES_SIM.txt"
cat > "$STAGE/LICENSES/LICENSE_ONNXRUNTIME_MIT.txt" <<'EOF'
MIT License

Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
EOF

# 2) Executable + bundled shared libraries + Stonefish shaders
cp -a "$BIN_SRC" "$STAGE/bin/mola_pipeline_sim"
chmod +x "$STAGE/bin/mola_pipeline_sim"
cp -a "$SF_INSTALL/lib"/libStonefish.so* "$STAGE/lib/"
cp -a "$ORT_ROOT/lib"/libonnxruntime*.so* "$STAGE/lib/"
cp -a "$SF_INSTALL/share/Stonefish/shaders/." "$STAGE/share/Stonefish/shaders/"

# Normalize RPATH on binary (and libStonefish if needed) to strictly $ORIGIN/../lib (no CI build path!)
if command -v patchelf >/dev/null 2>&1; then
    patchelf --set-rpath '$ORIGIN/../lib' "$STAGE/bin/mola_pipeline_sim"
    for so in "$STAGE/lib"/libStonefish.so*; do
        [ -f "$so" ] && [ ! -L "$so" ] && patchelf --set-rpath '$ORIGIN' "$so" || true
    done
    echo "[PKG] Patched RPATH to \$ORIGIN/../lib"
    readelf -d "$STAGE/bin/mola_pipeline_sim" | grep -E 'RPATH|RUNPATH' || true
else
    echo "[PKG] WARN: patchelf not found; keeping CMake RPATH"
fi

# 3) Scenarios (only git-tracked scenarios so experimental untracked scenes like reef2 are excluded)
if git -C "$REPO_ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    while IFS= read -r rel; do
        [ -f "$REPO_ROOT/$rel" ] && cp "$REPO_ROOT/$rel" "$STAGE/mola_auv_sim/scenarios/"
    done < <(git -C "$REPO_ROOT" ls-files "simulation/mbari_vehicles_sim/stonefish_ws/src/MOLA_AUV/mola_auv_sim/scenarios/*.scn")
else
    cp "$PKG_SRC/scenarios/"*.scn "$STAGE/mola_auv_sim/scenarios/"
fi

# 4) Runtime config files (waypoints, turbidity zones, ground truth JSONs needed at runtime)
for f in \
    pipeline_waypoints.csv \
    network_waypoints.csv \
    pipe500_waypoints.csv \
    reef2_waypoints.csv \
    turbidity_zones.json \
    defects_ground_truth.json \
    network_ground_truth.json \
    network_defects_ground_truth.json \
    pipe500_ground_truth.json \
    pipe500_defects_ground_truth.json \
    gallery_defects_ground_truth.json; do
    [ -f "$REPO_ROOT/config/$f" ] && cp "$REPO_ROOT/config/$f" "$STAGE/config/"
done

# 5) AI models (v3 defect detector + pipe segmentation)
cp "$REPO_ROOT/ai/models/defect_detector_v3.onnx" "$STAGE/ai/models/"
cp "$REPO_ROOT/ai/models/pipe_seg.onnx" "$STAGE/ai/models/"

# 6) Scene data directories (core + upgraded reef2 + white robot + procedural network/gallery; exclude dataset_*)
CORE_DATA_DIRS=(calibration_marker corals fish mola_auv pipeline reef reef2 robot_white rov_arms sand_floor seabed_extra)
NET_DATA_DIRS=(network fish_v2 defects_v2 pipe500)
GAL_DATA_DIRS=(gallery)

copy_data_dirs() {
    local dst="$1"; shift
    for d in "$@"; do
        if [ -d "$PKG_SRC/data/$d" ]; then
            cp -a "$PKG_SRC/data/$d" "$dst/"
        else
            echo "[PKG] WARN: data dir missing: $d"
        fi
    done
}

copy_data_dirs "$STAGE/mola_auv_sim/data" "${CORE_DATA_DIRS[@]}"
# Exclude Blender source .blend files from runtime package to keep tarball lean
find "$STAGE/mola_auv_sim/data" -name '*.blend' -delete
copy_data_dirs "$STAGE/mola_auv_sim/data" "${NET_DATA_DIRS[@]}"
copy_data_dirs "$STAGE/mola_auv_sim/data" "${GAL_DATA_DIRS[@]}"

echo "[PKG] Uncompressed staged directory sizes:"
du -sh "$STAGE" "$STAGE/mola_auv_sim/data"/* "$STAGE/ai/models" "$STAGE/lib" "$STAGE/share" 2>/dev/null || true

# Clean previous outputs for this version
rm -f "$OUT_DIR/${ARCHIVE_BASE}"*.tar.gz "$OUT_DIR/SHA256SUMS"

# Pack single all-in-one archive first and measure exact compressed size
FULL_TAR="$OUT_DIR/${ARCHIVE_BASE}.tar.gz"
echo "[PKG] Creating archive: $FULL_TAR"
tar -C "$WORK_TMP" -czf "$FULL_TAR" "$BUNDLE_NAME"
FULL_BYTES="$(stat -c%s "$FULL_TAR")"
FULL_MB="$(awk "BEGIN { printf \"%.1f\", $FULL_BYTES / 1048576 }")"
echo "[PKG] All-in-one archive size: ${FULL_MB} MB (${FULL_BYTES} bytes)"

# GitHub release limit is 2 GB; split if > 1.5 GB (1610612736 bytes)
SPLIT_LIMIT=1610612736
if [ "$FULL_BYTES" -gt "$SPLIT_LIMIT" ]; then
    echo "[PKG] Archive exceeds 1.5 GB -> splitting into core + assets-network + assets-gallery"
    rm -f "$FULL_TAR"

    # Network assets overlay archive
    NET_STAGE="$WORK_TMP/net_overlay/$BUNDLE_NAME/mola_auv_sim/data"
    mkdir -p "$NET_STAGE"
    for d in "${NET_DATA_DIRS[@]}"; do
        [ -d "$STAGE/mola_auv_sim/data/$d" ] && mv "$STAGE/mola_auv_sim/data/$d" "$NET_STAGE/"
    done
    tar -C "$WORK_TMP/net_overlay" -czf "$OUT_DIR/${ARCHIVE_BASE}-assets-network.tar.gz" "$BUNDLE_NAME"

    # Gallery assets overlay archive
    GAL_STAGE="$WORK_TMP/gal_overlay/$BUNDLE_NAME/mola_auv_sim/data"
    mkdir -p "$GAL_STAGE"
    for d in "${GAL_DATA_DIRS[@]}"; do
        [ -d "$STAGE/mola_auv_sim/data/$d" ] && mv "$STAGE/mola_auv_sim/data/$d" "$GAL_STAGE/"
    done
    tar -C "$WORK_TMP/gal_overlay" -czf "$OUT_DIR/${ARCHIVE_BASE}-assets-gallery.tar.gz" "$BUNDLE_NAME"

    # Core archive (inspection + reef + robot + bin + lib + shaders + AI v3)
    tar -C "$WORK_TMP" -czf "$OUT_DIR/${ARCHIVE_BASE}-core.tar.gz" "$BUNDLE_NAME"
fi

(
    cd "$OUT_DIR"
    sha256sum "${ARCHIVE_BASE}"*.tar.gz > SHA256SUMS
    echo "[PKG] Final release files:"
    ls -lh "${ARCHIVE_BASE}"*.tar.gz SHA256SUMS
    cat SHA256SUMS
)
