#!/usr/bin/env bash
# Build llama.cpp (pinned submodule) for the phone, CPU backend.
#   tools/build_llamacpp.sh cpu        -> build/llamacpp-cpu
#   tools/build_llamacpp.sh cpu-kleidi -> build/llamacpp-cpu-kleidi (Arm KleidiAI micro-kernels)
#   tools/build_llamacpp.sh opencl     -> build/llamacpp-opencl (Adreno GPU backend + CPU)
#     needs ~/src/OpenCL-Headers and an NDK build of ~/src/OpenCL-ICD-Loader (build-ndk/):
#     the loader is only linked for the libOpenCL.so soname; on the phone the vendor
#     /vendor/lib64/libOpenCL.so is used.
# Parallelism is capped (JOBS, default 6; one link at a time): a full -j LTO link
# OOM-killed the PC (14 GB RAM) once.
# LLAMA_SRC=<dir> SUFFIX=-name builds a patched source copy into build/llamacpp-<variant>-name.
# Flags match llama.cpp's own Snapdragon preset (armv8.7a+fp16+dotprod+i8mm, LTO, no OpenMP).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SDK=${ANDROID_HOME:-$HOME/Android/Sdk}
NDK=${ANDROID_NDK_HOME:-$SDK/ndk/28.2.13676358}
SRC=${LLAMA_SRC:-$ROOT/native/engines/llamacpp/llama.cpp}
variant=${1:-cpu}
extra=()
case $variant in
  cpu) ;;
  cpu-kleidi) extra+=(-DGGML_CPU_KLEIDIAI=ON) ;;
  opencl) CL=${OPENCL_SRC:-$HOME/src}
    extra+=(-DGGML_OPENCL=ON -DGGML_OPENCL_EMBED_KERNELS=ON -DGGML_OPENCL_USE_ADRENO_KERNELS=ON
            -DOpenCL_INCLUDE_DIR="$CL/OpenCL-Headers" -DOpenCL_LIBRARY="$CL/OpenCL-ICD-Loader/build-ndk/libOpenCL.so") ;;
  *) echo "unknown variant $variant" >&2; exit 1 ;;
esac
FLAGS="-march=armv8.7a+fp16+dotprod+i8mm -fvectorize -ffp-model=fast -fno-finite-math-only -flto=thin -D_GNU_SOURCE"
cmake -S "$SRC" -B "$ROOT/build/llamacpp-$variant${SUFFIX:-}" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-34 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="$FLAGS" -DCMAKE_CXX_FLAGS="$FLAGS" \
  -DCMAKE_JOB_POOLS="link=1" -DCMAKE_JOB_POOL_LINK=link -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF "${extra[@]}" >/dev/null
cmake --build "$ROOT/build/llamacpp-$variant${SUFFIX:-}" -j "${JOBS:-6}" --target llama-bench llama-perplexity llama-completion llama-tokenize 2>&1 | grep -E 'error|warning: unused' | head -20 || true
ls -la "$ROOT/build/llamacpp-$variant${SUFFIX:-}/bin/"
