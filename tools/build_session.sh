#!/usr/bin/env bash
# Build native/bench tools into build/session/: llama_session-<variant> for each llama.cpp
# build that exists (cpu, opencl: static; hexagon: against the shared package), genie_session, evict.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
NDK=${ANDROID_NDK_HOME:-$HOME/Android/Sdk/ndk/28.2.13676358}
QAIRT=${QAIRT:-$HOME/qairt/qairt/2.51.0.260929}
CXX="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android34-clang++ -std=c++17 -O2 -Wall -Wno-deprecated-declarations -static-libstdc++"
CAP="systemd-run --user --scope -p MemoryMax=8G -q"   # LTO links are memory hungry
S=$ROOT/native/bench; O=$ROOT/build/session; L=$ROOT/native/engines/llamacpp/llama.cpp
mkdir -p "$O"
$CXX -o "$O/evict" "$S/evict.cpp"
$CXX -I"$QAIRT/include/Genie" -o "$O/genie_session" "$S/genie_session.cpp" -L"$QAIRT/lib/aarch64-android" -lGenie
for v in cpu opencl; do
  B=$ROOT/build/llamacpp-$v; [ -f "$B/src/libllama.a" ] || continue
  extra=(); cl=()
  if [ $v = opencl ]; then
    extra=("$B/ggml/src/ggml-opencl/libggml-opencl.a"); cl=("$HOME/src/OpenCL-ICD-Loader/build-ndk/libOpenCL.so"); fi
  $CAP $CXX -march=armv8.7a+fp16+dotprod+i8mm -flto=thin -I"$L/include" -I"$L/ggml/include" -o "$O/llama_session-$v" \
    "$S/llama_session.cpp" -Wl,--start-group "$B/src/libllama.a" "$B/ggml/src/libggml.a" "$B/ggml/src/libggml-cpu.a" \
    "${extra[@]}" "$B/ggml/src/libggml-base.a" -Wl,--end-group "${cl[@]}" -llog -ldl -lm -s
done
P=$ROOT/build/llamacpp-hexagon-pkg
[ -d "$P" ] && $CXX -I"$L/include" -I"$L/ggml/include" -o "$O/llama_session-hexagon" "$S/llama_session.cpp" \
  -L"$P/lib" -lllama -lggml -lggml-cpu -lggml-base -Wl,--allow-shlib-undefined -s
ls -la "$O"
