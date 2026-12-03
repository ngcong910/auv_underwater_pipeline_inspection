#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
exec ros2 run mola_auv_control mola_auv_keyboard_teleop "$@"
