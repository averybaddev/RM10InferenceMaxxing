#!/usr/bin/env bash
# Install (or update) and launch the bench host on the phone.
set -euo pipefail; source "$(dirname "$0")/common.sh"
adb install -r "$ROOT/build/benchhost/rm10-benchhost.apk"
adb shell am start -n dev.rm10.benchhost/android.app.NativeActivity
