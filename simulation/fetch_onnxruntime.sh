#!/usr/bin/env bash
# Fetch the prebuilt ONNX Runtime C++ package (CPU) for Linux into <dest>/{include,lib}.
#   ./fetch_onnxruntime.sh <version> <dest-dir>
# Source 1: GitHub release tarball of microsoft/onnxruntime.
# Source 2: the official NuGet package Microsoft.ML.OnnxRuntime (same binaries + headers); used when
#           the GitHub download fails (it returned 404 on 2026-12-04).
set -euo pipefail
VER="${1:?version, e.g. 1.23.2}"
DEST="${2:?destination directory}"

case "$(uname -m)" in
    x86_64)  GH_ARCH="x64";     NUGET_RID="linux-x64" ;;
    aarch64) GH_ARCH="aarch64"; NUGET_RID="linux-arm64" ;;
    *) echo "fetch_onnxruntime: unsupported CPU $(uname -m)" >&2; exit 1 ;;
esac

if [ -f "$DEST/lib/libonnxruntime.so" ] && [ -f "$DEST/include/onnxruntime_cxx_api.h" ]; then
    echo "[ONNX] Already present: $DEST"
    exit 0
fi
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$DEST/include" "$DEST/lib"

GH_URL="https://github.com/microsoft/onnxruntime/releases/download/v$VER/onnxruntime-linux-$GH_ARCH-$VER.tgz"
if curl -fsSL "$GH_URL" -o "$TMP/ort.tgz"; then
    echo "[ONNX] Downloaded GitHub release $VER ($GH_ARCH)"
    tar -xzf "$TMP/ort.tgz" -C "$TMP"
    SRC="$TMP/onnxruntime-linux-$GH_ARCH-$VER"
    cp -a "$SRC/include/." "$DEST/include/"
    cp -a "$SRC/lib/." "$DEST/lib/"
else
    echo "[ONNX] GitHub release not available, using the NuGet package instead"
    NUGET_URL="https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$VER/microsoft.ml.onnxruntime.$VER.nupkg"
    curl -fsSL "$NUGET_URL" -o "$TMP/ort.nupkg"
    python3 - "$TMP/ort.nupkg" "$DEST" "$NUGET_RID" <<'PY'
import pathlib, sys, zipfile
pkg, dest, rid = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3]
with zipfile.ZipFile(pkg) as z:
    for name in z.namelist():
        if name.startswith("build/native/include/") and name.endswith(".h"):
            (dest / "include" / pathlib.Path(name).name).write_bytes(z.read(name))
        elif name.startswith(f"runtimes/{rid}/native/") and ".so" in name:
            (dest / "lib" / pathlib.Path(name).name).write_bytes(z.read(name))
PY
fi

# The library's SONAME is versioned; make sure the loader finds it whichever way it was packaged.
cd "$DEST/lib"
[ -f libonnxruntime.so ] || { echo "[ONNX] libonnxruntime.so missing after download" >&2; exit 1; }
for link in "libonnxruntime.so.1" "libonnxruntime.so.$VER"; do
    [ -e "$link" ] || ln -s libonnxruntime.so "$link"
done
echo "[ONNX] Ready: $DEST"
ls -l "$DEST/lib" | sed 's/^/[ONNX]   /'
