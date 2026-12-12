# llama.cpp OpenCL: llama-perplexity abort (commit 03ab4fa02) - found and patched

Symptom (2026-12-11): all four attempts (results/quality/llamacpp-opencl-*-crashed-*; -ngl 99, -fa off, -ub 128,
-ngl 36) aborted at the first chunk with `clEnqueueNDRangeKernel ... error -54` (CL_INVALID_WORK_GROUP_SIZE).

Cause (2026-12-12, from a debug build that prints the rejected call):

    kernel=kernel_gemm_noshuffle_q6_K_f32_tiled  global=38016x4x16  local=64x4x1 (= 256)
    driver limit for this kernel on our Adreno 830: CL_KERNEL_WORK_GROUP_SIZE = 192
    tensor=result_output  ne=151936x256

The "Q4_0" GGUF stores token_embd.weight, which is also the output matrix, as Q6_K. llama.cpp multiplies by it with
this kernel when several output rows are requested at once. Its work-group is hardcoded to 256, above the driver's
192. Chat and llama-bench request one output row and use a different kernel, so the speed baselines are unaffected.

Fix: native/engines/llamacpp/patches/opencl-q6k-tiled-workgroup.patch, NTILES 4 -> 2 (work-group 128). The math per
row is unchanged. The submodule stays clean; the patched build (`opencl-q6kfix`) is used only for the quality gate.

    git -C native/engines/llamacpp/llama.cpp archive HEAD | tar -x -C build/src-clfix      # after mkdir
    patch -p1 -d build/src-clfix < native/engines/llamacpp/patches/opencl-q6k-tiled-workgroup.patch
    LLAMA_SRC=$PWD/build/src-clfix SUFFIX=-q6kfix tools/build_llamacpp.sh opencl

Result, 40 chunks: PPL 9.5966 (+4.2%), KLD 0.0594 +/- 0.0015, top-1 89.4%.
