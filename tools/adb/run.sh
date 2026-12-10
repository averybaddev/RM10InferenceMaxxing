#!/usr/bin/env bash
# Run a pushed binary on the phone: tools/adb/run.sh membw --threads 8
set -euo pipefail; source "$(dirname "$0")/common.sh"
bin=$1; shift
adb shell "cd $DEV_DIR && ./$bin $*"
