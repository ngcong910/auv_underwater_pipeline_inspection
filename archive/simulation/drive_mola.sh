#!/usr/bin/env bash
set -e
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
exec /usr/bin/python3 "$AUV_SIM_ROOT/drive_mola.py"
