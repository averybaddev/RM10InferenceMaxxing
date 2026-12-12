#!/usr/bin/env bash
# Build llama.cpp (pinned submodule) with the Hexagon NPU backend, inside the
# Snapdragon toolchain Docker image (bundles the Hexagon SDK and the NDK).
#   tools/build_llamacpp_hexagon.sh   -> build/llamacpp-hexagon-pkg/{bin,lib}
# The container gets no network, a hard memory cap (PC has 14 GB RAM) and a copy of
# the pinned source, so the submodule stays clean. Thin LTO + one link at a time.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
IMAGE=${HEX_IMAGE:-ghcr.io/snapdragon-toolchain/arm64-android@sha256:e39e5e9c0957550a92c0de756b7556d81196c7c7f7328ed80de252bfb4878adf} # v0.8
SRC=$ROOT/build/src-hexagon; OUT=$ROOT/build/llamacpp-hexagon; PKG=$ROOT/build/llamacpp-hexagon-pkg
mkdir -p "$SRC" "$OUT" "$PKG"
git -C "$ROOT/native/engines/llamacpp/llama.cpp" archive HEAD | tar -x -C "$SRC"
cp "$SRC/docs/backend/snapdragon/CMakeUserPresets.json" "$SRC/"
FLAGS="-march=armv8.7a+fp16+dotprod+i8mm -fvectorize -ffp-model=fast -fno-finite-math-only -flto=thin -D_GNU_SOURCE"
inner="set -e; cd /src
cmake --preset arm64-android-snapdragon-release -B /out -DGGML_OPENCL=OFF -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DCMAKE_C_FLAGS='$FLAGS' -DCMAKE_CXX_FLAGS='$FLAGS' \
  -DCMAKE_JOB_POOLS=link=1 -DCMAKE_JOB_POOL_LINK=link | grep -iE 'hexagon|error|warn' || true
cmake --build /out -j ${JOBS:-6}
cmake --install /out --prefix /pkg >/dev/null"
run=(docker run --rm --network none --memory 8g --memory-swap 8g -u "$(id -u):$(id -g)" -e HOME=/tmp
     -v "$SRC:/src" -v "$OUT:/out" -v "$PKG:/pkg" "$IMAGE" bash -c "$inner")
# A login session older than the docker group membership needs sg to pick the group up.
if docker info >/dev/null 2>&1; then "${run[@]}"; else sg docker -c "$(printf '%q ' "${run[@]}")"; fi
ls -la "$PKG/lib" "$PKG/bin" | grep -E 'hexagon|htp|llama-(bench|perplexity|completion)'
