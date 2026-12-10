#!/usr/bin/env bash
# Cross-compile /native for the phone (arm64-v8a, API 35) into build/android.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
NDK="${ANDROID_NDK_HOME:-$HOME/Android/Sdk/ndk/28.2.13676358}"
cmake -S "$ROOT/native" -B "$ROOT/build/android" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-35 -DCMAKE_BUILD_TYPE=Release
cmake --build "$ROOT/build/android" -j
