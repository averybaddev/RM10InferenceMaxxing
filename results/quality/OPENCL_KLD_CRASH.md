# llama.cpp OpenCL: llama-perplexity --kl-divergence aborts (2026-12-11, commit 03ab4fa02)

All four attempts (results/quality/llamacpp-opencl-*-crashed-*) abort at the first chunk with
`clEnqueueNDRangeKernel ... error -54` (CL_INVALID_WORK_GROUP_SIZE) at ggml-opencl/cl-common.h:1025:
- -ngl 99 (flash attention auto), -ngl 99 -fa off, -ngl 99 -fa off -ub 128, -ngl 36 (output layer on CPU).

Normal inference on the same build works: llama-completion with a 1242-token prompt, -ngl 99:
prefill 230.6 tok/s, decode 19.8 tok/s (consistent with llama-bench). So only the all-positions-logits
path used by perplexity fails. GPU quality gate still TODO (find the failing kernel, e.g. with
GGML_SCHED_DEBUG / per-op offload, or patch the work-group size).
