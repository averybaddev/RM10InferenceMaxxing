#!/usr/bin/env bash
# One-time PC setup: Android command-line tools, platform-tools (adb), NDK, Ninja.
# Run it yourself: it asks you to accept Google's Android SDK licences.
set -euo pipefail
SDK="${ANDROID_HOME:-$HOME/Android/Sdk}"
NDK_VER="28.2.13676358"
mkdir -p "$SDK/cmdline-tools"
if [ ! -x "$SDK/cmdline-tools/latest/bin/sdkmanager" ]; then
  tmp=$(mktemp -d)
  curl -fL -o "$tmp/clt.zip" https://dl.google.com/android/repository/commandlinetools-linux-13114758_latest.zip
  unzip -q "$tmp/clt.zip" -d "$tmp"
  mv "$tmp/cmdline-tools" "$SDK/cmdline-tools/latest"
fi
SM="$SDK/cmdline-tools/latest/bin/sdkmanager"
"$SM" --licenses
"$SM" "platform-tools" "ndk;$NDK_VER" "platforms;android-35" "build-tools;35.0.0"
command -v ninja >/dev/null || sudo apt-get install -y ninja-build
cat <<MSG

Add to ~/.bashrc:
  export ANDROID_HOME=$SDK
  export ANDROID_NDK_HOME=$SDK/ndk/$NDK_VER
  export PATH=\$PATH:$SDK/platform-tools
MSG
