#!/usr/bin/env bash
# Pull everything from the phone's results folder into results/raw/<timestamp>.
set -euo pipefail; source "$(dirname "$0")/common.sh"
out="$ROOT/results/raw/$(date +%Y%m%d-%H%M%S)"; mkdir -p "$out"
adb pull $DEV_DIR/results/. "$out/" && echo "$out"
