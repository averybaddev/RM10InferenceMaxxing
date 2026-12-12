# Step 1 baselines — Qwen3-4B-Instruct-2507, greedy, Rise mode, 5 cooldown-gated reps (median, min–max)

| test   | llama.cpp CPU Q4_0 (plain) | llama.cpp GPU OpenCL Q4_0 | Genie NPU w4a16 (QAIRT 2.51, AI Hub 0.68) | llama.cpp NPU Hexagon Q4_0, careful 8-bit | llama.cpp NPU Hexagon Q4_0, default 8-bit |
|--------|----------------------------|---------------------------|-------------------------------------------|---|---|
| pp512  | 130.94 (126.79–134.22)     | 269.98 (266.08–271.36)    | 2197.8 (2032.5–2247.2), TTFT 233 ms       | 2768.5 (2730.3–2774.8) | 3103.2 (3061.9–3133.8) |
| pp2048 | 98.23 (97.04–98.77)        | 199.67 (198.78–200.73)    | 1941.8 (1938.0–1953.1), TTFT 1055 ms      | 2532.8 (2482.6–2579.8) | 2789.0 (2729.0–2812.5) |
| pp8192 | 47.70 (46.09–48.38) †      | 104.83 (104.71–107.66)    | not possible (4096 context)               | 1086.4 (1083.2–1100.5) | 1106.9 (1089.4–1116.5), 10 reps |
| tg128  | 25.29 (24.70–25.35)        | 21.00 (20.94–21.02)       | 23.93 (23.85–24.31)                       | 22.35 (21.26–22.39) | 22.80 (22.62–22.90) |
| tg512  | 21.89 (20.02–22.23)        | 20.77 (20.75–20.80)       | 23.90 (23.48–24.19)                       | 21.12 (21.07–21.13) | 21.59 (21.44–21.66) |

† CPU pp8192 without llama-bench's warm-up pass (--no-warmup): with it, one rep hits the 42 C battery limit. Reps 1-3 started
at 37 C and touched 42 C at the end, reps 4-5 started at 35 C and peaked at 40 C; thermal status reached 3 in all of them.
GPU pp8192 without warm-up is 105.51 (105.43–105.52, 3 reps), 0.6% above the number in the table, so the flag barely matters.
OpenCL: Adreno 830, -ngl 99, 2 CPU threads (0xc0), pp8192 rep 5 started from a much colder phone
(18 C battery vs 32–37 C), hence the 107.66 max; its earlier reps reached thermal status 2.
The "Q4_0" GGUF keeps its embedding/output matrix in Q6_K.
All runs except pp8192 on CPU and GPU: thermal status 0 throughout, battery <= 39 C.
Hexagon: `--device HTP0 -ngl 99 -fa on -ub 2048`, 6 CPU threads (0xfc; thread count makes no difference). "Default 8-bit" is
GGML_HEXAGON_MM_SELECT=3; "careful" adds GGML_HEXAGON_MM_FWHT=2. Not faster with other -ub values beyond 1-rep noise (1024 vs 2048).
Default-mode pp8192 is the 10-rep repro run (0 failures). In the morning run 1 of 5 reps died without an error message
(NOTE.txt in that folder); it did not recur, cause unknown.
Genie model load (init) ~4.1 s per process; bundle context 4096, so no pp8192.
Genie uses the bundle's default engine settings (n-threads 3, cpu-mask 0xe0, poll, burst); the sweep below found nothing better.
Details: results/llamacpp/CPU_BASELINE.md, results/genie/*-baseline-*/summary.json.

## Quality gate — wikitext-2 test, n_ctx 512, 40 chunks (10,200 scored tokens), vs F16 reference

| engine                      | PPL (F16 9.2063)      | KLD             | same top-1 | RMS Δp  |
|-----------------------------|-----------------------|-----------------|------------|---------|
| llama.cpp CPU Q4_0          | 9.4499 (+2.6%)        | 0.0530 ± 0.0014 | 90.0%      | 7.3%    |
| llama.cpp GPU OpenCL Q4_0 * | 9.5966 (+4.2%)        | 0.0594 ± 0.0015 | 89.4%      | 7.8%    |
| llama.cpp NPU, careful 8-bit| 9.5157 (+3.4%)        | 0.0599 ± 0.0015 | 89.4%      | 7.8%    |
| llama.cpp NPU, default 8-bit| 9.5372 (+3.6%)        | 0.0709 ± 0.0018 | 88.3%      | 8.4%    |
| llama.cpp NPU, FP16 (MM_SELECT=2) | NaN from chunk 13 | NaN         | -          | -       |
| same + FP32 intermediates (OPLOWER=0) | 19.9055 (+116%) | 0.7956 ± 0.0607 | 88.2%  | 10.3%   |
| Genie NPU w4a16 (AI Hub)    | 9.8888 (+7.4%)        | 0.1135 ± 0.0029 | 86.0%      | 10.5%   |

\* Needs our work-group patch; stock llama.cpp aborts here (results/quality/OPENCL_KLD_CRASH.md). Speeds are from the stock build.

Both FP16 modes break on the same chunk (13 of 40): KLD is 0.047 over chunks 1-12, then that one chunk scores ~30 (OPLOWER=0)
or NaN. Not usable for this model, so not benchmarked.

Reference: llama-perplexity --kl-divergence-base on the PC from the F16 GGUF (tools/bench/quality.sh make-base).
llama.cpp: llama-perplexity --kl-divergence on the phone. Genie: native/engines/genie/genie_kld (same tokens and
scored positions; teacher-forced custom sampler, so scored logits come from Genie's decode graph).
Genie's genie-t2t-run accuracy path only reports PPL, hence the custom tool.
Genie tuning sweep (n-threads/cpu-mask/poll, results/genie/*sweep*): defaults are best; poll=false costs ~15%.

## Step 1 status (2026-12-12, 18:05)

Done: speed and quality for llama.cpp CPU / GPU / NPU and Genie. MLC skipped (user decision).
Next, tools built and checked but no real results yet (after `tools/build_session.sh`, phone on the bench screen):

    tools/bench/session.sh cold cpu opencl hexagon genie
    tools/bench/session.sh cold-cached cpu opencl hexagon genie
    tools/bench/session.sh multiturn cpu opencl hexagon hexagon-careful genie
    BATT_RESUME_C=35 tools/bench/session.sh sustained genie hexagon opencl cpu

After that: energy per token (phone unplugged). llama_session reads within ~3% of llama-bench at the same context depth.
