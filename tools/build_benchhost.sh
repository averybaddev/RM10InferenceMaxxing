#!/usr/bin/env bash
# Build + sign the pure-native bench-host APK without Gradle or a JDK compiler.
# Output: build/benchhost/rm10-benchhost.apk   (install: tools/adb/install_benchhost.sh)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SDK=${ANDROID_HOME:-$HOME/Android/Sdk}
NDK=${ANDROID_NDK_HOME:-$SDK/ndk/28.2.13676358}
BT=$SDK/build-tools/35.0.0
JAR=$SDK/platforms/android-35/android.jar
CC=$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android31-clang
GLUE=$NDK/sources/android/native_app_glue
OUT=$ROOT/build/benchhost
rm -rf "$OUT"; mkdir -p "$OUT/lib/arm64-v8a"

"$CC" -O2 -fPIC -shared -I"$GLUE" -Wall \
  "$ROOT/app/benchhost/main.c" "$GLUE/android_native_app_glue.c" \
  -u ANativeActivity_onCreate -landroid -llog -Wl,-z,max-page-size=16384 \
  -o "$OUT/lib/arm64-v8a/libbenchhost.so"

"$BT/aapt2" link --manifest "$ROOT/app/benchhost/AndroidManifest.xml" -I "$JAR" -o "$OUT/unsigned.apk"
(cd "$OUT" && zip -q -r unsigned.apk lib)
"$BT/zipalign" -f -P 16 4 "$OUT/unsigned.apk" "$OUT/aligned.apk"

KS=$HOME/.android/debug.keystore   # standard Android debug key (public, well-known password)
if [ ! -f "$KS" ]; then
  mkdir -p "$(dirname "$KS")"
  keytool -genkeypair -keystore "$KS" -storepass android -keypass android -alias androiddebugkey \
    -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Android Debug,O=Android,C=US" >/dev/null
fi
"$BT/apksigner" sign --ks "$KS" --ks-pass pass:android --key-pass pass:android \
  --out "$OUT/rm10-benchhost.apk" "$OUT/aligned.apk"
echo "$OUT/rm10-benchhost.apk"
