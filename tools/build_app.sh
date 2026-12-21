#!/usr/bin/env bash
# Reproducible builder & deployer for RM10 Inference Android App (dev.rm10.inference).
# Usage:
#   tools/build_app.sh [--debug] [--install] [--push-models]
# Release is the default: a debug build draws the interface about twice as slowly, on the cores the engine needs.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$HOME/Android/Sdk/platform-tools:$PATH"
export JAVA_HOME="${JAVA_HOME:-$HOME/.local/jdks/jdk-21}"
export ANDROID_HOME="${ANDROID_HOME:-$HOME/Android/Sdk}"

VARIANT="Release"
DO_INSTALL=0
DO_PUSH_MODELS=0
for arg in "$@"; do
  case "$arg" in
    --release) VARIANT="Release" ;;
    --debug) VARIANT="Debug" ;;
    --install) DO_INSTALL=1 ;;
    --push-models) DO_PUSH_MODELS=1 ;;
    *) echo "Unknown arg: $arg" >&2; exit 1 ;;
  esac
done

echo "[1/4] Building native librm10_jni.so (arm64-v8a)..."
systemd-run --user --scope -p MemoryMax=8G \
  cmake --build "$ROOT/build/android" --target rm10_jni -j6

echo "[2/4] Staging native libraries into app/inference/app/src/main/jniLibs/arm64-v8a/..."
JNIDIR="$ROOT/app/inference/app/src/main/jniLibs/arm64-v8a"
HEXLIB="$ROOT/build/llamacpp-hexagon-pkg/lib"
mkdir -p "$JNIDIR"
cp -f "$ROOT/build/android/librm10_jni.so" "$JNIDIR/"
for lib in libggml.so libggml-base.so libggml-cpu.so libggml-hexagon.so libggml-htp-v79.so; do
  cp -f "$HEXLIB/$lib" "$JNIDIR/"
done
ls -lh "$JNIDIR"

echo "[3/4] Building Android APK (assemble${VARIANT})..."
GRADLE_BIN="$(find "$HOME/.gradle/wrapper/dists/gradle-8.13-bin" -path '*/bin/gradle' | head -n 1)"
if [[ -z "$GRADLE_BIN" ]]; then
  GRADLE_BIN="$(command -v gradle || true)"
fi
if [[ -z "$GRADLE_BIN" ]]; then
  echo "ERROR: gradle 8.13 not found in ~/.gradle/wrapper/dists" >&2
  exit 1
fi

cd "$ROOT/app/inference"
systemd-run --user --scope -p MemoryMax=8G \
  "$GRADLE_BIN" "assemble${VARIANT}" --no-daemon -Dorg.gradle.jvmargs="-Xmx3g"

VARIANT_LOWER="$(echo "$VARIANT" | tr '[:upper:]' '[:lower:]')"
APK="$ROOT/app/inference/app/build/outputs/apk/${VARIANT_LOWER}/app-${VARIANT_LOWER}.apk"
if [[ "$VARIANT" == "Release" && ! -f "$APK" ]]; then
  APK="$ROOT/app/inference/app/build/outputs/apk/release/app-release-unsigned.apk"
fi
ls -lh "$APK"

if [[ "$DO_INSTALL" == "1" ]]; then
  echo "[4/4] Installing APK on connected RedMagic 10 Pro..."
  adb install -r "$APK"
fi

if [[ "$DO_PUSH_MODELS" == "1" ]]; then
  DEST="/sdcard/Android/data/dev.rm10.inference/files/models"
  echo "Pushing Qwen3-4B (.rm10), EAGLE-3 (.rm10e3), and tokenizer (.rm10tok) to $DEST ..."
  adb shell "mkdir -p '$DEST'"
  MODEL_DIR="$HOME/models/qwen3-4b-instruct-2507"
  # Push only if missing or size differs to save time & flash writes
  push_if_needed() {
    local src="$1"
    local dst_name="$2"
    local local_sz remote_sz
    local_sz="$(stat -c %s "$src")"
    remote_sz="$(adb shell "stat -c %s '$DEST/$dst_name' 2>/dev/null || echo 0" | tr -d '\r\n')"
    if [[ "$local_sz" == "$remote_sz" ]]; then
      echo "  [skip] $dst_name already present ($local_sz bytes)"
    else
      echo "  [push] $dst_name ($((local_sz / 1048576)) MB)..."
      adb push "$src" "$DEST/$dst_name"
    fi
  }
  push_if_needed "$MODEL_DIR/Qwen3-4B-Instruct-2507-Q4_0-v3.rm10" "Qwen3-4B-Instruct-2507-Q4_0.rm10"
  push_if_needed "$MODEL_DIR/qwen3-4b-eagle3-mnn-q4_0.rm10e3" "qwen3-4b-eagle3-mnn-q4_0.rm10e3"
  push_if_needed "$MODEL_DIR/qwen3_tokenizer.rm10tok" "qwen3_tokenizer.rm10tok"
  adb shell "chmod 666 '$DEST'/*"
  adb shell "ls -lh '$DEST'"
fi

echo "Done! APK: $APK"
