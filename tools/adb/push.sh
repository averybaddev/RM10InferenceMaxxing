#!/usr/bin/env bash
# Push built binaries and device scripts to /data/local/tmp/rm10.
set -euo pipefail; source "$(dirname "$0")/common.sh"
adb shell mkdir -p $DEV_DIR/results
for f in "$ROOT"/build/android/{membw,memprobe,clbw} "$ROOT"/native/micro/*.sh; do
  [ -f "$f" ] && adb push "$f" $DEV_DIR/ >/dev/null && echo "pushed $(basename "$f")"
done
adb shell chmod 755 "$DEV_DIR/*"
